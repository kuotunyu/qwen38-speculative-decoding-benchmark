"""Analyze Method-v2 Qwen3.8 records without modifying legacy artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.extension.provenance import run_id_of, sha256_file, sha256_json  # noqa: E402
RAW_DIR = ROOT / "results" / "qwen38" / "raw"
OUT_DIR = ROOT / "results" / "qwen38" / "aggregated"
BOOTSTRAP_RESAMPLES = 10_000
REQUIRED_EXPERIMENTS = ("qwen38_core", "qwen38_bridge", "qwen38_context")
FORMAL_SOURCE_FILES = tuple(f"{name}.jsonl" for name in REQUIRED_EXPERIMENTS)
CANONICAL_SOURCE_MANIFEST = Path("configs/qwen38_canonical_sources.json")
CELL_COLUMNS = ("experiment", "config_id", "task", "prompt_id", "epoch")


def _ok_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return only completed request records with usable throughput values."""
    result = df.copy()
    if "status" in result:
        result = result[result["status"] == "ok"]
    result["predicted_per_second"] = pd.to_numeric(
        result.get("predicted_per_second"), errors="coerce"
    )
    return result[result["predicted_per_second"] > 0]


def _numeric_column(df: pd.DataFrame, name: str) -> pd.Series:
    """Return a numeric column, treating a missing counter as all zeroes."""
    if name not in df:
        return pd.Series(0.0, index=df.index)
    return pd.to_numeric(df[name], errors="coerce").fillna(0.0)


def _numeric_measure(df: pd.DataFrame, name: str) -> pd.Series:
    """Return a numeric measurement while preserving missing values as unknown."""
    if name not in df:
        return pd.Series(float("nan"), index=df.index)
    return pd.to_numeric(df[name], errors="coerce")


def _load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        value = yaml.safe_load(file)
    if not isinstance(value, dict):
        raise ValueError(f"YAML object expected in {path}")
    return value


def _prompt_language_flags(prompt: dict) -> tuple[bool, bool]:
    """Classify only explicit language fences in the frozen code prompts."""
    user = prompt.get("user", "")
    if not isinstance(user, str):
        return False, False
    lowered = user.lower()
    return "```python" in lowered, "```javascript" in lowered


def _comparison_group(config: dict) -> tuple:
    """Fields that must agree for a candidate to use a baseline comparison."""
    server = config.get("server") if isinstance(config.get("server"), dict) else {}
    return (
        config.get("model"), config.get("sampling"), config.get("context_target_tokens"),
        server.get("ctx_size"),
    )


def derive_required_coverage(project_root: Path = ROOT) -> dict[str, pd.DataFrame]:
    """Derive formal Method-v2 request cells and candidate/baseline pairs.

    Smoke is intentionally excluded: the three named experiment manifests are
    the completion contract. Language flags come from the frozen prompt source,
    not from generated model text.
    """
    tasks_cfg = _load_yaml(project_root / "configs" / "tasks.yaml")
    task_defs = tasks_cfg.get("tasks")
    if not isinstance(task_defs, dict):
        raise ValueError("configs/tasks.yaml is missing tasks")
    cells: list[dict] = []
    comparisons: list[dict] = []
    config_methods: list[dict] = []
    for experiment_name in REQUIRED_EXPERIMENTS:
        experiment = _load_yaml(
            project_root / "configs" / "experiments" / f"{experiment_name}.yaml"
        )
        tasks = experiment.get("tasks")
        configs = experiment.get("configs")
        epochs = experiment.get("epochs")
        if not isinstance(tasks, list) or not isinstance(configs, list) or not isinstance(epochs, int):
            raise ValueError(f"invalid experiment coverage configuration: {experiment_name}")
        prompt_limit = experiment.get("prompt_limit")
        prompts_by_task: dict[str, list[dict]] = {}
        for task in tasks:
            definition = task_defs.get(task)
            if not isinstance(definition, dict) or not isinstance(definition.get("prompts_file"), str):
                raise ValueError(f"missing prompt definition for task {task!r}")
            prompt_path = project_root / definition["prompts_file"]
            prompts = [
                json.loads(line) for line in prompt_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if prompt_limit is not None:
                prompts = prompts[:prompt_limit]
            prompts_by_task[task] = prompts
        for config in configs:
            config_id = config.get("id")
            if not isinstance(config_id, str):
                raise ValueError(f"config without id in {experiment_name}")
            config_methods.append({
                "experiment": experiment_name,
                "config_id": config_id,
                "spec_type": config.get("spec_type", "none"),
            })
            for epoch in range(epochs):
                for task, prompts in prompts_by_task.items():
                    for prompt in prompts:
                        prompt_id = prompt.get("id")
                        if not isinstance(prompt_id, str):
                            raise ValueError(f"prompt without id in {task}")
                        is_python, is_javascript = _prompt_language_flags(prompt)
                        cells.append({
                            "experiment": experiment_name,
                            "config_id": config_id,
                            "task": task,
                            "prompt_id": prompt_id,
                            "epoch": epoch,
                            "python_syntax_required": task == "code" and is_python,
                            "javascript_code": task == "code" and is_javascript,
                        })
        baselines: dict[tuple, list[dict]] = {}
        for config in configs:
            if config.get("spec_type", "none") == "none":
                baselines.setdefault(_comparison_group(config), []).append(config)
        for candidate in configs:
            if candidate.get("spec_type", "none") == "none":
                continue
            matches = baselines.get(_comparison_group(candidate), [])
            if len(matches) != 1:
                raise ValueError(
                    f"candidate {candidate.get('id')!r} in {experiment_name} does not have exactly one baseline"
                )
            comparisons.append({
                "experiment": experiment_name,
                "baseline_id": matches[0]["id"],
                "candidate_id": candidate["id"],
            })
    return {
        "request_cells": pd.DataFrame(cells),
        "required_comparisons": pd.DataFrame(comparisons),
        "config_methods": pd.DataFrame(config_methods),
    }


def _quantile(values: list[float], probability: float) -> float:
    """Linear quantile, kept local so bootstrap output is platform-stable."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _bootstrap_ci(speedups: list[float], seed: int) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(speedups)
    medians = [
        float(statistics.median(speedups[rng.randrange(n)] for _ in range(n)))
        for _ in range(BOOTSTRAP_RESAMPLES)
    ]
    return _quantile(medians, 0.025), _quantile(medians, 0.975)


def paired_prompt_summary(
    df: pd.DataFrame,
    baseline_id: str,
    candidate_id: str,
    bootstrap_seed: int = 20260823,
) -> pd.DataFrame:
    """Summarize prompt-paired speedups from per-config, per-prompt medians.

    Each configuration is first reduced across epochs for the same task and
    prompt. The candidate/baseline ratio is then computed for only prompts
    available in both configurations. Acceptance is pooled from the original
    candidate records belonging to those paired prompts.
    """
    required = {"task", "prompt_id", "config_id", "predicted_per_second"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"records are missing required columns: {', '.join(sorted(missing))}")

    ok = _ok_rows(df)
    baseline = ok[ok["config_id"] == baseline_id]
    candidate = ok[ok["config_id"] == candidate_id]
    base_medians = baseline.groupby(["task", "prompt_id"], dropna=False)[
        "predicted_per_second"
    ].median().rename("baseline_tok_s")
    candidate_medians = candidate.groupby(["task", "prompt_id"], dropna=False)[
        "predicted_per_second"
    ].median().rename("candidate_tok_s")
    paired = pd.concat([base_medians, candidate_medians], axis=1).dropna()
    paired = paired[paired["baseline_tok_s"] > 0].copy()
    paired["speedup"] = paired["candidate_tok_s"] / paired["baseline_tok_s"]

    rows: list[dict] = []
    for task, group in paired.reset_index().groupby("task", sort=True):
        speedups = [float(value) for value in group["speedup"]]
        ci_low, ci_high = _bootstrap_ci(speedups, bootstrap_seed)
        paired_keys = set(group["prompt_id"])
        task_candidate = candidate[
            (candidate["task"] == task) & (candidate["prompt_id"].isin(paired_keys))
        ].copy()
        drafted = _numeric_column(task_candidate, "draft_n").sum()
        accepted = _numeric_column(task_candidate, "draft_n_accepted").sum()
        rows.append({
            "task": task,
            "baseline_id": baseline_id,
            "candidate_id": candidate_id,
            "n_prompts": len(group),
            "speedup_median": float(statistics.median(speedups)),
            "speedup_ci_low": ci_low,
            "speedup_ci_high": ci_high,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "drafted_sum": float(drafted),
            "accepted_sum": float(accepted),
            "acceptance_pooled": float(accepted / drafted) if drafted > 0 else None,
        })
    return pd.DataFrame(rows)


def _read_jsonl_records(path: Path) -> list[dict]:
    records: list[dict] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON in {path}:{line_number}: {error.msg}") from error
        if not isinstance(record, dict):
            raise ValueError(f"record in {path}:{line_number} is not a JSON object")
        record["source_file"] = path.name
        records.append(record)
    return records


def _canonical_sources(project_root: Path, raw_dir: Path) -> dict[str, dict]:
    manifest_path = project_root / CANONICAL_SOURCE_MANIFEST
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"canonical source manifest missing: {manifest_path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"canonical source manifest is invalid JSON: {error}") from error
    sources = manifest.get("sources") if isinstance(manifest, dict) else None
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != 1
        or not isinstance(sources, dict)
    ):
        raise ValueError("canonical source manifest must use schema_version 1 with sources")
    if set(sources) != set(REQUIRED_EXPERIMENTS):
        raise ValueError("canonical source manifest must name exactly the three formal experiments")
    for experiment in REQUIRED_EXPERIMENTS:
        source = sources[experiment]
        filename = f"{experiment}.jsonl"
        if not isinstance(source, dict):
            raise ValueError(f"canonical source entry is invalid: {experiment}")
        if source.get("experiment") != experiment or source.get("filename") != filename:
            raise ValueError(f"canonical source/experiment alignment mismatch: {experiment}")
        configured_path = project_root / str(source.get("path", ""))
        expected_path = raw_dir / filename
        if configured_path.resolve() != expected_path.resolve():
            raise ValueError(
                f"canonical source path mismatch for {experiment}: "
                f"{configured_path} != {expected_path}"
            )
        if not expected_path.is_file():
            raise ValueError(f"required canonical raw file(s) missing: {filename}")
        expected_bytes = source.get("bytes")
        actual_bytes = expected_path.stat().st_size
        if not isinstance(expected_bytes, int) or actual_bytes != expected_bytes:
            raise ValueError(
                f"canonical source size mismatch for {filename}: "
                f"expected {expected_bytes!r}, got {actual_bytes}"
            )
        expected_sha = source.get("sha256")
        actual_sha = sha256_file(expected_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"canonical source SHA256 mismatch for {filename}: "
                f"expected {expected_sha!r}, got {actual_sha}"
            )
        runner_commit = source.get("runner_commit")
        if not isinstance(runner_commit, str) or len(runner_commit) != 40:
            raise ValueError(f"canonical source runner_commit is invalid: {experiment}")
    return sources


def _expected_provenance(project_root: Path, sources: dict[str, dict]) -> dict[tuple, dict]:
    tasks_cfg = _load_yaml(project_root / "configs" / "tasks.yaml")
    models_cfg = _load_yaml(project_root / "configs" / "models.yaml")
    runtime_path = project_root / models_cfg.get(
        "extension_runtime", {}
    ).get("runtime_manifest", "docs/qwen38-runtime-manifest.json")
    try:
        runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot load frozen runtime manifest: {runtime_path}: {error}") from error
    runtime_models = runtime.get("models") if isinstance(runtime.get("models"), dict) else {}
    task_defs = tasks_cfg.get("tasks") if isinstance(tasks_cfg.get("tasks"), dict) else {}
    expected: dict[tuple, dict] = {}
    for experiment_name in REQUIRED_EXPERIMENTS:
        experiment = _load_yaml(
            project_root / "configs" / "experiments" / f"{experiment_name}.yaml"
        )
        prompt_limit = experiment.get("prompt_limit")
        prompts_by_task = {}
        for task in experiment.get("tasks", []):
            definition = task_defs.get(task, {})
            prompt_path = project_root / str(definition.get("prompts_file", ""))
            prompts = [
                json.loads(line) for line in prompt_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            prompts_by_task[task] = prompts[:prompt_limit] if prompt_limit is not None else prompts
        for config in experiment.get("configs", []):
            model_key = config.get("model")
            draft_key = config.get("draft_model")
            try:
                model_sha = runtime_models[model_key]["sha256"]
                draft_sha = runtime_models[draft_key]["sha256"] if draft_key else None
            except (KeyError, TypeError) as error:
                raise ValueError(
                    f"frozen runtime manifest lacks model provenance for {config.get('id')}"
                ) from error
            for epoch in range(experiment.get("epochs", 0)):
                for task, prompts in prompts_by_task.items():
                    for prompt in prompts:
                        cell = (
                            experiment_name, config["id"], task, prompt["id"], epoch
                        )
                        if cell in expected:
                            raise ValueError(f"duplicate expected schedule cell: {cell}")
                        identity = {
                            "experiment": experiment_name,
                            "method_version": 2,
                            "config_id": config["id"],
                            "task": task,
                            "prompt_id": prompt["id"],
                            "epoch": epoch,
                            "engine_commit": runtime.get("engine_commit"),
                            "engine_sha256": runtime.get("binary_sha256"),
                            "model_sha256": model_sha,
                            "draft_model_sha256": draft_sha,
                            "config_sha256": sha256_json(config),
                            "prompt_sha256": sha256_json(prompt),
                            "runner_commit": sources[experiment_name]["runner_commit"],
                        }
                        expected[cell] = {
                            **identity,
                            "run_id": run_id_of(identity),
                            "model": model_key,
                            "draft_model": draft_key,
                            "spec_type": config.get("spec_type", "none"),
                        }
    return expected


def _verify_formal_provenance(
    records: list[dict], project_root: Path, sources: dict[str, dict]
) -> None:
    expected = _expected_provenance(project_root, sources)
    counts: dict[tuple, int] = {}
    for record in records:
        cell = tuple(record.get(column) for column in CELL_COLUMNS)
        counts[cell] = counts.get(cell, 0) + 1
    if set(counts) != set(expected) or any(count != 1 for count in counts.values()):
        missing = len(set(expected).difference(counts))
        extra = len(set(counts).difference(expected))
        duplicates = sum(count - 1 for count in counts.values() if count > 1)
        raise ValueError(
            "formal records do not match the exact expected schedule: "
            f"missing={missing}, extra={extra}, duplicates={duplicates}"
        )

    identity_fields = (
        "experiment", "method_version", "config_id", "task", "prompt_id", "epoch",
        "engine_commit", "engine_sha256", "model_sha256", "draft_model_sha256",
        "config_sha256", "prompt_sha256", "runner_commit", "run_id", "model",
        "draft_model", "spec_type",
    )
    for record in records:
        cell = tuple(record.get(column) for column in CELL_COLUMNS)
        contract = expected[cell]
        expected_source = f"{record.get('experiment')}.jsonl"
        if record.get("source_file") != expected_source:
            raise ValueError(
                f"source/experiment alignment mismatch for cell {cell}: "
                f"source_file={record.get('source_file')!r}"
            )
        for field in identity_fields:
            if record.get(field) != contract.get(field):
                raise ValueError(
                    f"formal provenance {field} mismatch for cell {cell}: "
                    f"expected {contract.get(field)!r}, got {record.get(field)!r}"
                )
        content = record.get("content")
        if not isinstance(content, str):
            raise ValueError(f"formal content is not a string for cell {cell}")
        actual_content_sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if record.get("content_sha256") != actual_content_sha:
            raise ValueError(f"formal provenance content_sha256 mismatch for cell {cell}")


def _normalize_ngram_zero_counters(records: list[dict]) -> int:
    normalized = 0
    for record in records:
        if (
            record.get("spec_type") == "ngram-mod"
            and record.get("draft_n") is None
            and record.get("draft_n_accepted") is None
        ):
            record["draft_n"] = 0
            record["draft_n_accepted"] = 0
            normalized += 1
    return normalized


def _read_raw_inputs(
    raw_dir: Path, project_root: Path = ROOT
) -> tuple[pd.DataFrame, dict]:
    """Verify and read exactly the three pinned canonical source blobs."""
    missing = [name for name in FORMAL_SOURCE_FILES if not (raw_dir / name).is_file()]
    if missing:
        raise ValueError(
            "required canonical raw file(s) missing: " + ", ".join(missing)
        )

    sources = _canonical_sources(project_root, raw_dir)
    records = []
    for name in FORMAL_SOURCE_FILES:
        formal_records = _read_jsonl_records(raw_dir / name)
        records.extend(formal_records)
    if not records:
        raise ValueError(f"no formal Qwen3.8 records found in {raw_dir}")
    _verify_formal_provenance(records, project_root, sources)
    normalized_ngram_zero_counter_record_count = _normalize_ngram_zero_counters(records)

    diagnostic_files = sorted(
        path for path in raw_dir.glob("*.jsonl") if path.name not in FORMAL_SOURCE_FILES
    )
    diagnostic_record_count = 0
    diagnostic_failure_count = 0
    for path in diagnostic_files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            diagnostic_record_count += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                diagnostic_failure_count += 1
                continue
            if not isinstance(record, dict) or record.get("status") != "ok":
                diagnostic_failure_count += 1

    inventory = {
        "formal_source_files": list(FORMAL_SOURCE_FILES),
        "canonical_source_manifest": CANONICAL_SOURCE_MANIFEST.as_posix(),
        "canonical_sources_verified": True,
        "excluded_diagnostic_source_files": [path.name for path in diagnostic_files],
        "diagnostic_record_count": diagnostic_record_count,
        "diagnostic_failure_count": diagnostic_failure_count,
        "normalized_ngram_zero_counter_record_count": (
            normalized_ngram_zero_counter_record_count
        ),
    }
    return pd.DataFrame(records), inventory


def _read_raw_records(raw_dir: Path) -> pd.DataFrame:
    """Compatibility wrapper returning only canonical formal records."""
    return _read_raw_inputs(raw_dir)[0]


def _by_config_task(df: pd.DataFrame) -> pd.DataFrame:
    ok = _ok_rows(df)
    if ok.empty:
        return pd.DataFrame(columns=[
            "config_id", "task", "n", "tok_s_median", "ttft_client_ms_median",
            "total_client_ms_median",
            "vram_loaded_mb_median", "vram_peak_mb_median",
            "vram_load_delta_mb_median", "vram_peak_delta_mb_median",
            "draft_activity_rows", "draft_activity_fraction", "drafted_sum",
            "accepted_sum", "acceptance_pooled",
        ])
    rows = []
    for (config_id, task), group in ok.groupby(["config_id", "task"], dropna=False):
        drafted = _numeric_column(group, "draft_n").sum()
        accepted = _numeric_column(group, "draft_n_accepted").sum()
        ttft = _numeric_measure(group, "ttft_client_ms")
        total_client = _numeric_measure(group, "total_client_ms")
        vram_before = _numeric_measure(group, "vram_before_mb")
        vram_loaded = _numeric_measure(group, "vram_loaded_mb")
        vram_peak = _numeric_measure(group, "vram_peak_mb")
        draft_activity = _numeric_measure(group, "draft_n").fillna(0).gt(0)
        rows.append({
            "config_id": config_id,
            "task": task,
            "n": len(group),
            "tok_s_median": group["predicted_per_second"].median(),
            "ttft_client_ms_median": ttft.median(),
            "total_client_ms_median": total_client.median(),
            "vram_loaded_mb_median": vram_loaded.median(),
            "vram_peak_mb_median": vram_peak.median(),
            "vram_load_delta_mb_median": (vram_loaded - vram_before).median(),
            "vram_peak_delta_mb_median": (vram_peak - vram_before).median(),
            "draft_activity_rows": int(draft_activity.sum()),
            "draft_activity_fraction": float(draft_activity.mean()),
            "drafted_sum": drafted,
            "accepted_sum": accepted,
            "acceptance_pooled": accepted / drafted if drafted > 0 else None,
        })
    return pd.DataFrame(rows)


def _speculation_counter_inventory(df: pd.DataFrame, coverage: dict) -> dict:
    """Validate strict draft counters and content-dependent ngram activity."""
    methods = coverage.get("config_methods", pd.DataFrame())
    if methods.empty:
        methods = pd.DataFrame(columns=["experiment", "config_id", "spec_type"])
    ok = df[df["status"] == "ok"].copy() if "status" in df else df.copy()

    strict_methods = methods[methods["spec_type"].isin(["draft-simple", "draft-mtp"])]
    strict = ok.merge(
        strict_methods[["experiment", "config_id"]],
        on=["experiment", "config_id"], how="inner",
    )
    strict_drafted = _numeric_measure(strict, "draft_n")
    strict_accepted = _numeric_measure(strict, "draft_n_accepted")
    strict_valid = (
        strict_drafted.gt(0)
        & strict_accepted.gt(0)
        & strict_accepted.le(strict_drafted)
    )

    ngram_methods = methods[methods["spec_type"] == "ngram-mod"]
    ngram = ok.merge(
        ngram_methods[["experiment", "config_id"]],
        on=["experiment", "config_id"], how="inner",
    )
    ngram_drafted = _numeric_measure(ngram, "draft_n")
    ngram_accepted = _numeric_measure(ngram, "draft_n_accepted")
    ngram_valid = (
        ngram_drafted.notna()
        & ngram_accepted.notna()
        & ngram_drafted.ge(0)
        & ngram_accepted.ge(0)
        & ngram_accepted.le(ngram_drafted)
    )

    task_activity = []
    if not ngram.empty:
        for (experiment, config_id, task), group in ngram.groupby(
            ["experiment", "config_id", "task"], sort=True, dropna=False
        ):
            drafted = float(_numeric_measure(group, "draft_n").sum())
            accepted = float(_numeric_measure(group, "draft_n_accepted").sum())
            active_rows = int(_numeric_measure(group, "draft_n").fillna(0).gt(0).sum())
            task_activity.append({
                "experiment": experiment,
                "config_id": config_id,
                "task": task,
                "record_count": int(len(group)),
                "active_record_count": active_rows,
                "drafted_sum": drafted,
                "accepted_sum": accepted,
                "acceptance_pooled": accepted / drafted if drafted > 0 else None,
            })

    active_ngram_configs = 0
    for method in ngram_methods.to_dict("records"):
        group = ngram[
            (ngram["experiment"] == method["experiment"])
            & (ngram["config_id"] == method["config_id"])
        ]
        if float(_numeric_measure(group, "draft_n").sum()) > 0:
            active_ngram_configs += 1
    ngram_drafted_sum = float(ngram_drafted.sum())
    checks = {
        "all_draft_model_and_mtp_rows_have_nonzero_counters": (
            len(strict) > 0 and bool(strict_valid.all())
        ) if len(strict_methods) > 0 else True,
        "all_ngram_rows_have_explicit_valid_counters": (
            len(ngram) > 0 and bool(ngram_valid.all())
        ) if len(ngram_methods) > 0 else True,
        "all_ngram_configs_have_pooled_draft_activity": (
            active_ngram_configs == len(ngram_methods)
        ),
        "ngram_has_overall_pooled_draft_activity": (
            ngram_drafted_sum > 0
        ) if len(ngram_methods) > 0 else True,
    }
    return {
        "strict_record_count": int(len(strict)),
        "strict_valid_record_count": int(strict_valid.sum()),
        "ngram_record_count": int(len(ngram)),
        "ngram_valid_record_count": int(ngram_valid.sum()),
        "ngram_active_record_count": int(ngram_drafted.fillna(0).gt(0).sum()),
        "ngram_config_count": int(len(ngram_methods)),
        "ngram_active_config_count": active_ngram_configs,
        "ngram_drafted_sum": ngram_drafted_sum,
        "ngram_accepted_sum": float(ngram_accepted.sum()),
        "ngram_task_activity": task_activity,
        "checks": checks,
    }


def _quality_rows(df: pd.DataFrame, coverage: dict[str, pd.DataFrame]) -> pd.DataFrame:
    from scripts.extension.quality import validate_output

    columns = [
        "run_id", "experiment", "config_id", "task", "prompt_id", "epoch",
        "nonempty", "json_valid", "code_syntax_valid", "notes",
        "json_direct_valid", "json_fenced_valid",
    ]
    if "status" not in df:
        return pd.DataFrame(columns=columns)
    expected = coverage["request_cells"]
    javascript_keys = set(
        expected[expected["javascript_code"]][list(CELL_COLUMNS)]
        .itertuples(index=False, name=None)
    )
    rows = []
    for _, record in df[df["status"] == "ok"].iterrows():
        result = validate_output(
            str(record.get("task", "")),
            record.get("prompt") if isinstance(record.get("prompt"), dict) else {},
            record.get("content", ""),
        )
        record_key = tuple(record.get(column) for column in CELL_COLUMNS)
        if record_key in javascript_keys:
            result["code_syntax_valid"] = None
            result["notes"].append("javascript syntax explicitly unverified")
        rows.append({
            "run_id": record.get("run_id"), "experiment": record.get("experiment"),
            "config_id": record.get("config_id"), "task": record.get("task"),
            "prompt_id": record.get("prompt_id"), "epoch": record.get("epoch"), **result,
        })
    return pd.DataFrame(rows, columns=columns)


def _coverage_matches(expected: pd.DataFrame, observed: pd.DataFrame) -> pd.DataFrame:
    """Mark each expected request cell with the matching observed row count."""
    if expected.empty:
        return expected.copy()
    available = observed.copy()
    for column in CELL_COLUMNS:
        if column not in available:
            available[column] = None
    counts = available.groupby(list(CELL_COLUMNS), dropna=False).size().rename("observed_count")
    representatives = available.drop_duplicates(list(CELL_COLUMNS))
    result = expected.merge(counts, on=list(CELL_COLUMNS), how="left")
    value_columns = [column for column in representatives if column not in CELL_COLUMNS]
    if value_columns:
        result = result.merge(
            representatives[[*CELL_COLUMNS, *value_columns]],
            on=list(CELL_COLUMNS), how="left",
        )
    return result.fillna({"observed_count": 0})


def _completion_gate(df: pd.DataFrame, quality: pd.DataFrame, coverage: dict[str, pd.DataFrame]) -> dict:
    """Enforce complete formal-run coverage; no absence is treated as success."""
    expected = coverage["request_cells"]
    comparisons = coverage["required_comparisons"]
    successful = df[df["status"] == "ok"].copy() if "status" in df else df.iloc[0:0]
    usable = _ok_rows(df)
    failures = df[df["status"] != "ok"] if "status" in df else df
    successful_matches = _coverage_matches(expected, successful)
    usable_matches = _coverage_matches(expected, usable)
    quality_matches = _coverage_matches(expected, quality)
    expected_json = expected[expected["task"] == "json_extract"]
    expected_python = expected[expected["python_syntax_required"]]
    expected_javascript = expected[expected["javascript_code"]]
    json_quality = _coverage_matches(expected_json, quality[quality["task"] == "json_extract"])
    python_quality = _coverage_matches(expected_python, quality)
    javascript_quality = _coverage_matches(expected_javascript, quality)
    counter_inventory = _speculation_counter_inventory(df, coverage)

    if quality.empty:
        nonempty_matches = quality_matches.assign(nonempty=False)
    else:
        nonempty_matches = expected.merge(
            quality[[*CELL_COLUMNS, "nonempty"]], on=list(CELL_COLUMNS), how="left"
        )
    observed_usable = int((usable_matches["observed_count"] > 0).sum())
    duplicate_usable = int((usable_matches["observed_count"] > 1).sum())
    invalid_or_duplicate_success = int((successful_matches["observed_count"] != 1).sum())
    observed_quality = int((quality_matches["observed_count"] > 0).sum())
    observed_valid_json = int(
        (json_quality["observed_count"].gt(0) & json_quality["json_valid"].eq(True)).sum()
    ) if not json_quality.empty and "json_valid" in json_quality else 0
    observed_direct_valid_json = int(
        (json_quality["observed_count"].gt(0) & json_quality["json_direct_valid"].eq(True)).sum()
    ) if not json_quality.empty and "json_direct_valid" in json_quality else 0
    observed_fenced_valid_json = int(
        (json_quality["observed_count"].gt(0) & json_quality["json_fenced_valid"].eq(True)).sum()
    ) if not json_quality.empty and "json_fenced_valid" in json_quality else 0
    observed_python_valid = int(
        (python_quality["observed_count"].gt(0) & python_quality["code_syntax_valid"].eq(True)).sum()
    ) if not python_quality.empty and "code_syntax_valid" in python_quality else 0
    python_unverified = int(
        (python_quality["observed_count"].gt(0) & python_quality["code_syntax_valid"].isna()).sum()
    ) if not python_quality.empty and "code_syntax_valid" in python_quality else 0
    python_invalid = int(
        (python_quality["observed_count"].gt(0) & python_quality["code_syntax_valid"].eq(False)).sum()
    ) if not python_quality.empty and "code_syntax_valid" in python_quality else 0
    javascript_unverified = int(
        (javascript_quality["observed_count"].gt(0) & javascript_quality["code_syntax_valid"].isna()).sum()
    ) if not javascript_quality.empty and "code_syntax_valid" in javascript_quality else 0

    observed_pairs = 0
    for pair in comparisons.to_dict("records"):
        summary = paired_prompt_summary(usable, pair["baseline_id"], pair["candidate_id"])
        if not summary.empty:
            observed_pairs += 1
    checks = {
        "raw_records_present": len(df) > 0,
        "all_expected_request_cells_have_one_usable_success": (
            observed_usable == len(expected) and invalid_or_duplicate_success == 0
        ),
        "no_duplicate_usable_success_cells": duplicate_usable == 0,
        "no_formal_failure_records": len(failures) == 0,
        "all_expected_quality_rows_present": observed_quality == len(expected),
        "all_expected_outputs_nonempty": bool(
            len(expected) > 0 and nonempty_matches["nonempty"].eq(True).all()
        ),
        "all_expected_json_extract_outputs_valid": observed_valid_json == len(expected_json),
        "all_expected_python_outputs_syntax_valid": observed_python_valid == len(expected_python),
        "all_required_candidate_baseline_comparisons_present": observed_pairs == len(comparisons),
        **counter_inventory["checks"],
    }
    failing_conditions = [name for name, passed in checks.items() if not passed]
    if observed_usable != len(expected):
        failing_conditions.append("missing_or_nonpositive_successful_request_cells")
    if invalid_or_duplicate_success:
        failing_conditions.append("expected_request_cells_do_not_have_exactly_one_success_record")
    if duplicate_usable:
        failing_conditions.append("duplicate_usable_successful_request_cells")
    if len(failures):
        failing_conditions.append("formal_failure_records_present")
    if observed_quality != len(expected):
        failing_conditions.append("missing_required_quality_rows")
    if int((json_quality["observed_count"] > 0).sum()) != len(expected_json):
        failing_conditions.append("missing_required_json_extract_quality_rows")
    if observed_valid_json != len(expected_json):
        failing_conditions.append("invalid_required_json_extract_outputs")
    if int((python_quality["observed_count"] > 0).sum()) != len(expected_python):
        failing_conditions.append("missing_required_python_quality_rows")
    if python_unverified:
        failing_conditions.append("unverified_required_python_syntax_rows")
    if python_invalid:
        failing_conditions.append("invalid_required_python_syntax_rows")
    if observed_pairs != len(comparisons):
        failing_conditions.append("missing_required_paired_comparisons")
    return {
        "raw_record_count": int(len(df)),
        "successful_record_count": int(len(successful)),
        "usable_successful_record_count": int(len(usable)),
        "failure_record_count": int(len(failures)),
        "expected_request_count": int(len(expected)),
        "observed_success_cell_count": int((successful_matches["observed_count"] > 0).sum()),
        "observed_usable_success_count": observed_usable,
        "invalid_or_duplicate_success_cell_count": invalid_or_duplicate_success,
        "expected_json_extract_count": int(len(expected_json)),
        "observed_valid_json_count": observed_valid_json,
        "observed_direct_valid_json_count": observed_direct_valid_json,
        "observed_fenced_valid_json_count": observed_fenced_valid_json,
        "expected_python_code_count": int(len(expected_python)),
        "observed_python_syntax_valid_count": observed_python_valid,
        "expected_javascript_code_count": int(len(expected_javascript)),
        "javascript_code_unverified_count": javascript_unverified,
        "expected_paired_comparison_count": int(len(comparisons)),
        "observed_paired_comparison_count": observed_pairs,
        "speculation_counters": counter_inventory,
        "checks": checks,
        "failing_conditions": list(dict.fromkeys(failing_conditions)),
        "passed": all(checks.values()) and not failing_conditions,
    }


def analyze(
    raw_dir: Path = RAW_DIR,
    out_dir: Path = OUT_DIR,
    project_root: Path = ROOT,
) -> dict:
    """Write the five extension-only artifacts and return the completion gate."""
    df, input_inventory = _read_raw_inputs(raw_dir, project_root)
    coverage = derive_required_coverage(project_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_config = _by_config_task(df)
    with (out_dir / "by_config_task.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        by_config.to_csv(file, index=False, lineterminator="\n")

    paired = []
    for comparison in coverage["required_comparisons"].to_dict("records"):
        experiment = comparison["experiment"]
        summary = paired_prompt_summary(
            df[df["experiment"] == experiment],
            comparison["baseline_id"],
            comparison["candidate_id"],
        )
        if not summary.empty:
            summary.insert(0, "experiment", experiment)
            paired.append(summary)
    paired_columns = [
        "experiment", "task", "baseline_id", "candidate_id", "n_prompts", "speedup_median",
        "speedup_ci_low", "speedup_ci_high", "bootstrap_resamples", "drafted_sum",
        "accepted_sum", "acceptance_pooled",
    ]
    if paired:
        paired_df = pd.concat(
            [frame.dropna(axis="columns", how="all") for frame in paired],
            ignore_index=True,
        ).reindex(columns=paired_columns)
    else:
        paired_df = pd.DataFrame(columns=paired_columns)
    with (out_dir / "paired_speedups.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        paired_df.to_csv(file, index=False, lineterminator="\n")

    quality = _quality_rows(df, coverage)
    with (out_dir / "quality.csv").open("w", encoding="utf-8", newline="") as file:
        quality.to_csv(file, index=False, lineterminator="\n")
    failures = df[df.get("status", pd.Series(dtype=object)) != "ok"] if "status" in df else df
    with (out_dir / "failures.csv").open("w", encoding="utf-8", newline="") as file:
        failures.to_csv(file, index=False, lineterminator="\n")
    gate = _completion_gate(df, quality, coverage)
    gate["input_inventory"] = input_inventory
    with (out_dir / "completion_gate.json").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        file.write(json.dumps(gate, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    return gate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    try:
        gate = analyze(args.raw_dir, args.out_dir, args.project_root)
    except ValueError as error:
        print(f"analysis failed: {error}", file=sys.stderr)
        return 1
    print(f"wrote extension analysis to {args.out_dir}; completion gate: {gate['passed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
