"""Method-v2 extension runner with epoch restarts and immutable identities."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.engines.llamacpp import LlamaCppServer  # noqa: E402
from scripts.extension.preflight import (  # noqa: E402
    inspect_runtime_artifacts,
    validate_config,
    validate_manifest,
    validate_observed_runtime,
)
from scripts.extension.provenance import run_id_of, sha256_json  # noqa: E402
from scripts.extension.records import make_failure_record  # noqa: E402
from scripts.extension.schedule import build_epoch_schedule  # noqa: E402
from scripts.vram_monitor import VramMonitor, query_gpu_info, query_vram_mb  # noqa: E402

CHAT_TEMPLATE_TOKEN_RESERVE = 64
EMPTY_GPU_INFO = {
    "gpu_name": None,
    "driver_version": None,
    "vram_total": None,
    "cuda_compatibility": None,
}


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_prompts(tasks_cfg: dict, task: str, limit: int | None) -> list[dict]:
    path = ROOT / tasks_cfg["tasks"][task]["prompts_file"]
    prompts = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return prompts[:limit] if limit is not None else prompts


def _runtime_path(models_cfg: dict) -> Path:
    configured = Path(models_cfg["extension_runtime"]["runtime_manifest"])
    return configured if configured.is_absolute() else ROOT / configured


def _load_runtime_manifest(models_cfg: dict) -> dict:
    path = _runtime_path(models_cfg)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"runtime manifest not found: {path}") from error
    except json.JSONDecodeError as error:
        raise RuntimeError(f"runtime manifest is not valid JSON: {path}: {error}") from error


def _extension_models_config(models_cfg: dict) -> dict:
    """Overlay the extension runtime only for this runner's server instances."""

    result = copy.deepcopy(models_cfg)
    extension = result["extension_runtime"]
    wsl = result["wsl"]
    for key in ("distro", "llama_server_bin", "models_dir"):
        if key in extension:
            wsl[key] = extension[key]
    wsl["llama_cpp_commit"] = extension["engine_commit"]
    return result


def _runner_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _append_jsonl(path: Path, record: dict) -> None:
    payload = (json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    try:
        os.write(descriptor, payload)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    completed = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            completed.add(json.loads(line)["run_id"])
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    return completed


def _model_sha(runtime: dict, model_key: str | None) -> str | None:
    if model_key is None:
        return None
    return runtime["models"][model_key]["sha256"]


def _request_identity(
    experiment: dict,
    config: dict,
    runtime: dict,
    runner_commit: str,
    task: str,
    prompt: dict,
    epoch: int,
) -> dict:
    draft_key = config.get("draft_model")
    return {
        "experiment": experiment["name"],
        "method_version": 2,
        "config_id": config["id"],
        "task": task,
        "prompt_id": prompt["id"],
        "epoch": epoch,
        "engine_commit": runtime["engine_commit"],
        "engine_sha256": runtime["binary_sha256"],
        "model_sha256": _model_sha(runtime, config["model"]),
        "draft_model_sha256": _model_sha(runtime, draft_key),
        "config_sha256": sha256_json(config),
        "prompt_sha256": sha256_json(prompt),
        "runner_commit": runner_commit,
    }


def _lifecycle_identity(
    experiment: dict,
    config: dict,
    runtime: dict,
    runner_commit: str,
    epoch: int,
    stage: str,
) -> dict:
    identity = {
        "experiment": experiment["name"],
        "method_version": 2,
        "config_id": config["id"],
        "task": None,
        "prompt_id": None,
        "epoch": epoch,
        "lifecycle_stage": stage,
        "engine_commit": runtime["engine_commit"],
        "engine_sha256": runtime["binary_sha256"],
        "model_sha256": _model_sha(runtime, config["model"]),
        "draft_model_sha256": _model_sha(runtime, config.get("draft_model")),
        "config_sha256": sha256_json(config),
        "runner_commit": runner_commit,
    }
    return {**identity, "run_id": run_id_of(identity)}


def _with_run_id(identity: dict) -> dict:
    return {**identity, "run_id": run_id_of(identity)}


def _server_kwargs(config: dict) -> dict:
    server = config["server"]
    return {
        "spec_type": config.get("spec_type", "none"),
        "draft_key": config.get("draft_model"),
        "spec_n_max": config.get("spec_n_max"),
        "spec_n_min": config.get("spec_n_min"),
        "spec_p_min": config.get("spec_p_min"),
        "ctx_size": server["ctx_size"],
        "n_gpu_layers": server["n_gpu_layers"],
        "parallel": server["parallel"],
        "jinja": server["jinja"],
        "flash_attn": server["flash_attn"],
        "kv_cache_type": server["kv_cache_type"],
        "fit": server["fit"],
        "no_mmproj": server["no_mmproj"],
        "extra_server_args": list(server.get("extra_server_args", [])),
    }


def _context_prompt(server, original: str, target_tokens: int) -> tuple[str, int]:
    """Repeat original text, then binary-search a character prefix under target."""

    unit = original + "\n\n"
    repetitions = 1
    while len(server.tokenize(unit * repetitions)) <= target_tokens:
        repetitions *= 2
    repeated = unit * repetitions
    low, high = 0, len(repeated)
    best = ""
    best_count = 0
    while low <= high:
        midpoint = (low + high) // 2
        candidate = repeated[:midpoint]
        candidate_count = len(server.tokenize(candidate))
        if candidate_count <= target_tokens:
            best = candidate
            best_count = candidate_count
            low = midpoint + 1
        else:
            high = midpoint - 1
    return best, best_count


def _failure(
    identity: dict,
    stage: str,
    error: BaseException,
    launch: dict,
    gpu_info: dict | None = None,
    server=None,
) -> dict:
    stderr_tail = None
    if server is not None and hasattr(server, "stderr_tail"):
        try:
            stderr_tail = server.stderr_tail()
        except Exception:
            stderr_tail = None
    record = make_failure_record(identity, stage, error, launch, stderr_tail)
    record["ts"] = datetime.now(timezone.utc).isoformat()
    record.update(gpu_info or EMPTY_GPU_INFO)
    return record


def _server_failure_stage(server, fallback_stage: str) -> str:
    """Classify only confirmed process/health loss without replacing the cause."""

    if server is None:
        return fallback_stage
    if hasattr(server, "is_alive"):
        try:
            if not server.is_alive():
                return "server_death"
        except Exception:
            return fallback_stage
    # A start timeout can leave a live process that is not ready yet. That remains
    # a load failure; later lifecycle/request failures also require a healthy server.
    if fallback_stage != "load" and hasattr(server, "is_healthy"):
        try:
            if not server.is_healthy():
                return "server_death"
        except Exception:
            return fallback_stage
    return fallback_stage


def run_experiment(
    exp_path: Path,
    out_dir: Path,
    server_factory=LlamaCppServer,
) -> int:
    experiment = load_yaml(exp_path)
    models_cfg = load_yaml(ROOT / "configs" / "models.yaml")
    tasks_cfg = load_yaml(ROOT / "configs" / "tasks.yaml")
    runtime = _load_runtime_manifest(models_cfg)
    errors = validate_manifest(models_cfg, experiment, runtime)
    if not errors:
        try:
            observed = inspect_runtime_artifacts(models_cfg, experiment, runtime)
        except RuntimeError as error:
            errors.append(str(error))
        else:
            errors.extend(
                validate_observed_runtime(models_cfg, experiment, runtime, observed)
            )
    if errors:
        raise ValueError("preflight failed:\n- " + "\n- ".join(errors))

    out_path = out_dir / f"{experiment['name']}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _completed_ids(out_path)
    server_models_cfg = _extension_models_config(models_cfg)
    system_prompt = tasks_cfg["system_prompt"]
    seed_base = tasks_cfg["seed_base"]
    runner_commit = _runner_commit()
    prompt_limit = experiment.get("prompt_limit")
    prompts_by_task = {
        task: load_prompts(tasks_cfg, task, prompt_limit)
        for task in experiment["tasks"]
    }
    total_written = 0
    abort_run = False

    for config in experiment["configs"]:
        sampling = dict(tasks_cfg["sampling"][config["sampling"]])
        overrides = dict(config.get("request_overrides") or {})
        for epoch in range(experiment["epochs"]):
            schedule = build_epoch_schedule(
                prompts_by_task, epoch, experiment["schedule_seed"]
            )
            pending = [
                (task, prompt, _with_run_id(_request_identity(
                    experiment, config, runtime, runner_commit, task, prompt, epoch
                )))
                for task, prompt in schedule
            ]
            pending = [item for item in pending if item[2]["run_id"] not in done]
            if not pending:
                continue
            blocking_failure_ids = {
                _lifecycle_identity(
                    experiment, config, runtime, runner_commit, epoch, stage
                )["run_id"]
                for stage in (
                    "gpu_info", "vram_baseline", "load", "vram_loaded",
                    "warmup", "props",
                )
            }
            if blocking_failure_ids & done:
                continue

            server = None
            launch: dict = {"binary_path": runtime.get("binary_path")}
            gpu_info = dict(EMPTY_GPU_INFO)
            try:
                try:
                    gpu_info = query_gpu_info()
                except Exception as error:
                    identity = _lifecycle_identity(
                        experiment, config, runtime, runner_commit, epoch, "gpu_info"
                    )
                    if identity["run_id"] not in done:
                        record = _failure(identity, "gpu_info", error, launch, gpu_info)
                        _append_jsonl(out_path, record)
                        done.add(identity["run_id"])
                        total_written += 1
                    continue

                try:
                    server = server_factory(
                        server_models_cfg, config["model"], **_server_kwargs(config)
                    )
                    launch = server.launch_provenance()
                except Exception as error:
                    identity = _lifecycle_identity(
                        experiment, config, runtime, runner_commit, epoch, "load"
                    )
                    if identity["run_id"] not in done:
                        record = _failure(
                            identity, "load", error, launch, gpu_info, server
                        )
                        _append_jsonl(out_path, record)
                        done.add(identity["run_id"])
                        total_written += 1
                    continue

                try:
                    vram_before = query_vram_mb()
                except Exception as error:
                    identity = _lifecycle_identity(
                        experiment, config, runtime, runner_commit, epoch,
                        "vram_baseline",
                    )
                    if identity["run_id"] not in done:
                        record = _failure(
                            identity, "vram_baseline", error, launch, gpu_info
                        )
                        _append_jsonl(out_path, record)
                        done.add(identity["run_id"])
                        total_written += 1
                    continue

                try:
                    server.start()
                except Exception as error:
                    stage = _server_failure_stage(server, "load")
                    identity = _lifecycle_identity(
                        experiment, config, runtime, runner_commit, epoch, "load"
                    )
                    if identity["run_id"] not in done:
                        record = _failure(
                            identity, stage, error, launch, gpu_info, server
                        )
                        _append_jsonl(out_path, record)
                        done.add(identity["run_id"])
                        total_written += 1
                    if stage == "server_death":
                        return total_written
                    continue

                try:
                    vram_loaded = query_vram_mb()
                except Exception as error:
                    identity = _lifecycle_identity(
                        experiment, config, runtime, runner_commit, epoch, "vram_loaded"
                    )
                    if identity["run_id"] not in done:
                        record = _failure(
                            identity, "vram_loaded", error, launch, gpu_info
                        )
                        _append_jsonl(out_path, record)
                        done.add(identity["run_id"])
                        total_written += 1
                    continue

                try:
                    for _ in range(2):
                        server.chat(
                            system_prompt,
                            "Say OK.",
                            max_tokens=16,
                            sampling={"temperature": 0.0},
                            seed=seed_base,
                        )
                except Exception as error:
                    stage = _server_failure_stage(server, "warmup")
                    identity = _lifecycle_identity(
                        experiment, config, runtime, runner_commit, epoch, "warmup"
                    )
                    if identity["run_id"] not in done:
                        record = _failure(
                            identity, stage, error, launch, gpu_info, server
                        )
                        _append_jsonl(out_path, record)
                        done.add(identity["run_id"])
                        total_written += 1
                    if stage == "server_death":
                        return total_written
                    continue

                try:
                    props = server.props()
                except Exception as error:
                    stage = _server_failure_stage(server, "props")
                    identity = _lifecycle_identity(
                        experiment, config, runtime, runner_commit, epoch, "props"
                    )
                    if identity["run_id"] not in done:
                        record = _failure(
                            identity, stage, error, launch, gpu_info, server
                        )
                        _append_jsonl(out_path, record)
                        done.add(identity["run_id"])
                        total_written += 1
                    if stage == "server_death":
                        return total_written
                    continue

                for task, prompt, identity in pending:
                    user = prompt["user"]
                    max_tokens = tasks_cfg["tasks"][task]["max_tokens"]
                    target = config.get(
                        "context_target_tokens", experiment.get("context_target_tokens")
                    )
                    context_actual_tokens = None
                    if target is not None:
                        try:
                            system_tokens = len(server.tokenize(system_prompt))
                            prompt_budget = (
                                target - max_tokens - system_tokens
                                - CHAT_TEMPLATE_TOKEN_RESERVE
                            )
                            if prompt_budget < 1:
                                raise ValueError(
                                    f"context target {target} leaves no prompt capacity"
                                )
                            user, context_actual_tokens = _context_prompt(
                                server, user, prompt_budget
                            )
                        except Exception as error:
                            stage = _server_failure_stage(server, "tokenize")
                            record = _failure(
                                identity, stage, error, launch, gpu_info, server
                            )
                            _append_jsonl(out_path, record)
                            done.add(identity["run_id"])
                            total_written += 1
                            if stage == "server_death":
                                abort_run = True
                                break
                            continue

                    monitor = VramMonitor(interval=0.2)
                    monitor.start()
                    try:
                        result = server.chat(
                            system_prompt,
                            user,
                            max_tokens=max_tokens,
                            sampling=sampling,
                            seed=seed_base + epoch,
                            request_overrides=overrides,
                        )
                    except Exception as error:
                        stage = _server_failure_stage(server, "request")
                        record = _failure(
                            identity, stage, error, launch, gpu_info, server
                        )
                        record["vram_peak_mb"] = monitor.stop()
                        _append_jsonl(out_path, record)
                        done.add(identity["run_id"])
                        total_written += 1
                        if stage == "server_death":
                            abort_run = True
                            break
                        continue

                    vram_peak = monitor.stop()
                    if monitor.successful_samples < 1:
                        details = "; ".join(
                            f"{type(error).__name__}: {error}"
                            for error in monitor.errors
                        ) or "no samples returned"
                        record = _failure(
                            identity,
                            "vram_sampling",
                            RuntimeError(
                                f"VRAM monitor collected no successful samples: {details}"
                            ),
                            launch,
                            gpu_info,
                            server,
                        )
                        record["vram_peak_mb"] = None
                        _append_jsonl(out_path, record)
                        done.add(identity["run_id"])
                        total_written += 1
                        continue
                    content = result.pop("content", "")
                    record = {
                        **identity,
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "status": "ok",
                        "engine": "llamacpp",
                        "model": config["model"],
                        "draft_model": config.get("draft_model"),
                        "spec_type": config.get("spec_type", "none"),
                        "spec_n_max": config.get("spec_n_max"),
                        "sampling": sampling,
                        "seed": seed_base + epoch,
                        "max_tokens": max_tokens,
                        "request_overrides": overrides,
                        "context_target_tokens": target,
                        "context_actual_tokens": context_actual_tokens,
                        "launch": launch,
                        "server_props": props,
                        "content": content,
                        "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
                        "vram_before_mb": vram_before,
                        "vram_loaded_mb": vram_loaded,
                        "vram_peak_mb": vram_peak,
                        **gpu_info,
                        **result,
                    }
                    _append_jsonl(out_path, record)
                    done.add(identity["run_id"])
                    total_written += 1
            finally:
                if server is not None:
                    try:
                        server.stop()
                    except Exception as error:
                        identity = _lifecycle_identity(
                            experiment, config, runtime, runner_commit, epoch, "stop"
                        )
                        if identity["run_id"] not in done:
                            record = _failure(
                                identity, "stop", error, launch, gpu_info, server
                            )
                            _append_jsonl(out_path, record)
                            done.add(identity["run_id"])
                            total_written += 1
            if abort_run:
                return total_written

    return total_written


def _print_errors(errors: list[str]) -> int:
    if not errors:
        print("configuration valid")
        return 0
    print("configuration invalid:")
    for error in errors:
        print(f"- {error}")
    return 1


def _run_result_errors(
    experiment: dict, records: list[dict], runner_commit: str
) -> list[str]:
    current = [
        record for record in records
        if record.get("experiment") == experiment.get("name")
        and record.get("runner_commit") == runner_commit
    ]
    errors: list[str] = []
    if not current:
        return ["run produced no records for the current runner provenance"]
    failures = [record for record in current if record.get("status") != "ok"]
    if failures:
        errors.append(f"run preserved {len(failures)} lifecycle/request failure record(s)")
    if experiment.get("name") == "qwen38_smoke":
        successful = [record for record in current if record.get("status") == "ok"]
        if any(not str(record.get("content", "")).strip() for record in successful):
            errors.append("smoke gate found an empty output")
        usable = [
            record for record in successful
            if str(record.get("content", "")).strip()
            and isinstance(record.get("predicted_per_second"), (int, float))
            and record["predicted_per_second"] > 0
        ]
        configured = [
            config for config in experiment.get("configs", [])
            if isinstance(config, dict) and isinstance(config.get("id"), str)
        ]
        for config in configured:
            if not any(
                record.get("config_id") == config["id"]
                and record.get("spec_type") == config.get("spec_type", "none")
                for record in usable
            ):
                errors.append(
                    f"smoke gate lacks a usable success for configured config {config['id']}"
                )
        required_methods = {
            "none": "baseline smoke",
            "draft-mtp": "MTP smoke",
            "ngram-mod": "ngram smoke",
        }
        for spec_type, label in required_methods.items():
            method_configs = [
                config for config in configured
                if config.get("spec_type", "none") == spec_type
            ]
            if not method_configs:
                errors.append(f"qwen38_smoke experiment is missing configured {label}")
            elif not any(
                record.get("config_id") in {config["id"] for config in method_configs}
                and record.get("spec_type") == spec_type
                for record in usable
            ):
                errors.append(f"smoke gate lacks a usable {label} result")
        mtp = [record for record in usable if record.get("spec_type") == "draft-mtp"]
        if not mtp or any(
            not isinstance(record.get("draft_n"), (int, float))
            or record["draft_n"] <= 0
            or not isinstance(record.get("draft_n_accepted"), (int, float))
            or record["draft_n_accepted"] <= 0
            or record["draft_n_accepted"] > record["draft_n"]
            for record in mtp
        ):
            errors.append("smoke gate requires active MTP draft counters")
    return errors


def _records_from(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("results/qwen38/raw"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate-config-only", action="store_true")
    mode.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)

    experiment = load_yaml(args.experiment)
    models_cfg = load_yaml(ROOT / "configs" / "models.yaml")
    if args.validate_config_only:
        return _print_errors(validate_config(models_cfg, experiment))

    if args.preflight_only:
        try:
            runtime = _load_runtime_manifest(models_cfg)
        except RuntimeError as error:
            print(f"preflight failed:\n- {error}")
            return 1
        errors = validate_manifest(models_cfg, experiment, runtime)
        if not errors:
            try:
                observed = inspect_runtime_artifacts(models_cfg, experiment, runtime)
            except RuntimeError as error:
                errors.append(str(error))
            else:
                errors.extend(
                    validate_observed_runtime(models_cfg, experiment, runtime, observed)
                )
        return _print_errors(errors)

    try:
        written = run_experiment(args.experiment, args.out_dir)
    except (RuntimeError, ValueError) as error:
        print(error)
        return 1
    print(f"done. wrote {written} new records")
    out_path = args.out_dir / f"{experiment['name']}.jsonl"
    errors = _run_result_errors(experiment, _records_from(out_path), _runner_commit())
    if errors:
        for error in errors:
            print(f"run failed: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
