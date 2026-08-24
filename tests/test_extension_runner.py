import json
from pathlib import Path

import pytest
import yaml

import scripts.run_extension as runner
from scripts.run_extension import run_experiment


MODEL_SHA = "e103abf9d914d1d7b2f2592f055f2759a71195c350a01c135f71aaae86bca52b"
ENGINE_COMMIT = "70adb1b4cea5ee39f867792c78dc59320921eda7"


class FakeMonitor:
    intervals = []

    def __init__(self, interval):
        self.intervals.append(interval)
        self.successful_samples = 1
        self.errors = []

    def start(self):
        return None

    def stop(self):
        return 1234


class ZeroSampleMonitor(FakeMonitor):
    def __init__(self, interval):
        super().__init__(interval)
        self.successful_samples = 0
        self.errors = [RuntimeError("nvidia-smi sample failed")]

    def stop(self):
        return 0


class FakeServer:
    instances = []
    starts = 0
    stops = 0
    chats = []
    fail_request = False

    def __init__(self, models_cfg, model_key, **kwargs):
        self.models_cfg = models_cfg
        self.model_key = model_key
        self.kwargs = kwargs
        self.alive = False
        self._failed = False
        type(self).instances.append(self)

    @classmethod
    def reset(cls):
        cls.instances = []
        cls.starts = 0
        cls.stops = 0
        cls.chats = []
        cls.fail_request = False
        FakeMonitor.intervals = []

    def start(self):
        type(self).starts += 1
        self.alive = True

    def stop(self):
        type(self).stops += 1
        self.alive = False

    def chat(self, system, user, *, max_tokens, sampling, seed, request_overrides=None):
        type(self).chats.append((user, seed, max_tokens))
        if user != "Say OK." and type(self).fail_request and not self._failed:
            self._failed = True
            raise RuntimeError("request exploded")
        return {
            "content": "ok",
            "prompt_n": len(user),
            "predicted_n": 2,
            "predicted_per_second": 10.0,
        }

    def props(self):
        return {"build": "fake"}

    def is_alive(self):
        return self.alive

    def is_healthy(self):
        return self.alive

    def stderr_tail(self):
        return "captured server assertion"

    def launch_provenance(self):
        return {
            "argv": [self.models_cfg["wsl"]["llama_server_bin"], self.model_key],
            "binary_path": self.models_cfg["wsl"]["llama_server_bin"],
            "model_path": f"{self.models_cfg['wsl']['models_dir']}/model.gguf",
            "options": self.kwargs,
        }

    def tokenize(self, text):
        return list(text.encode("utf-8"))


class LoadFailServer(FakeServer):
    def start(self):
        type(self).starts += 1
        self.alive = True
        raise RuntimeError("load exploded")


class StartDeadServer(FakeServer):
    def start(self):
        type(self).starts += 1
        self.alive = False
        raise RuntimeError("server aborted during start")


class AliveLoadTimeoutServer(FakeServer):
    def start(self):
        type(self).starts += 1
        self.alive = True
        raise TimeoutError("server stayed alive but did not become healthy")


class WarmupDeadServer(FakeServer):
    def chat(self, system, user, *, max_tokens, sampling, seed, request_overrides=None):
        if user == "Say OK.":
            self.alive = False
            raise RuntimeError("server aborted during warmup")
        return super().chat(
            system, user, max_tokens=max_tokens, sampling=sampling, seed=seed,
            request_overrides=request_overrides,
        )


class PropsDeadServer(FakeServer):
    def props(self):
        raise RuntimeError("server aborted during props")

    def is_healthy(self):
        return False


class CrashingServer(FakeServer):
    def chat(self, system, user, *, max_tokens, sampling, seed, request_overrides=None):
        if user != "Say OK.":
            self.alive = False
            raise RuntimeError("server aborted")
        return super().chat(
            system, user, max_tokens=max_tokens, sampling=sampling, seed=seed,
            request_overrides=request_overrides,
        )


class InitFailServer(FakeServer):
    def __init__(self, models_cfg, model_key, **kwargs):
        raise RuntimeError("construction exploded")


class PostChatTokenizeFailServer(FakeServer):
    def __init__(self, models_cfg, model_key, **kwargs):
        super().__init__(models_cfg, model_key, **kwargs)
        self.measured_chat_finished = False
        self.last_measured_user = None

    def chat(self, system, user, *, max_tokens, sampling, seed, request_overrides=None):
        result = super().chat(
            system, user, max_tokens=max_tokens, sampling=sampling, seed=seed,
            request_overrides=request_overrides,
        )
        if user != "Say OK.":
            self.measured_chat_finished = True
            self.last_measured_user = user
        return result

    def tokenize(self, text):
        if self.measured_chat_finished and text == self.last_measured_user:
            raise RuntimeError("post-chat tokenize must not happen")
        if text == "system":
            self.measured_chat_finished = False
        return super().tokenize(text)


class TokenizeDeadServer(FakeServer):
    def tokenize(self, text):
        self.alive = False
        raise RuntimeError("server aborted during tokenize")


def write_fixture(root: Path, *, epochs=2, prompt_limit=None, context_target=None):
    (root / "configs" / "experiments").mkdir(parents=True)
    (root / "prompts" / "code").mkdir(parents=True)
    (root / "prompts" / "json").mkdir(parents=True)
    (root / "docs").mkdir(parents=True)

    models = {
        "wsl": {
            "distro": "legacy",
            "llama_server_bin": "/legacy/llama-server",
            "llama_cpp_commit": "legacy",
            "models_dir": "/legacy/models",
        },
        "extension_runtime": {
            "distro": "extension",
            "llama_server_bin": "/ext/llama-server",
            "llama_cpp_source": "/ext/source",
            "engine_commit": ENGINE_COMMIT,
            "engine_tag": "b10588",
            "models_dir": "/ext/models",
            "runtime_manifest": "docs/qwen38-runtime-manifest.json",
        },
        "server": {"host": "127.0.0.1", "port": 18080, "ctx_size": 8192,
                   "n_gpu_layers": 999},
        "models": {
            "qwen38": {
                "file": "model.gguf",
                "repo": "bartowski/Qwen3.8-27B-GGUF",
                "revision": "rev",
                "size_bytes": 4,
                "sha256": MODEL_SHA,
                "family": "qwen38",
            }
        },
        "family_args": {"qwen38": {"extra_server_args": ["--chat-template-kwargs", "{}"]}},
    }
    tasks = {
        "system_prompt": "system",
        "seed_base": 1000,
        "sampling": {"t0": {"temperature": 0.0}},
        "tasks": {
            "code": {"prompts_file": "prompts/code/prompts.jsonl", "max_tokens": 16},
            "json": {"prompts_file": "prompts/json/prompts.jsonl", "max_tokens": 8},
        },
    }
    config = {
        "id": "base",
        "model": "qwen38",
        "spec_type": "none",
        "sampling": "t0",
        "server": {
            "ctx_size": context_target or 8192,
            "n_gpu_layers": 999,
            "parallel": 1,
            "jinja": True,
            "flash_attn": True,
            "kv_cache_type": "q8_0",
            "fit": False,
            "no_mmproj": True,
        },
    }
    if context_target is not None:
        config["context_target_tokens"] = context_target
    experiment = {
        "name": "fixture",
        "engine": "llamacpp",
        "method_version": 2,
        "tasks": ["code", "json"],
        "epochs": epochs,
        "schedule_seed": 7,
        "restart_each_epoch": True,
        "configs": [config],
    }
    if prompt_limit is not None:
        experiment["prompt_limit"] = prompt_limit

    runtime = {
        "wsl_distro": "extension",
        "engine_commit": ENGINE_COMMIT,
        "engine_tag": "b10588",
        "binary_path": "/ext/llama-server",
        "binary_size_bytes": 4,
        "binary_sha256": "a" * 64,
        "engine_source_path": "/ext/source",
        "engine_version": "fixture build",
        "models": {
            "qwen38": {
                "path": "/ext/models/model.gguf",
                "sha256": MODEL_SHA,
                "size_bytes": 4,
                "revision": "rev",
            }
        },
    }

    (root / "configs" / "models.yaml").write_text(yaml.safe_dump(models), encoding="utf-8")
    (root / "configs" / "tasks.yaml").write_text(yaml.safe_dump(tasks), encoding="utf-8")
    (root / "configs" / "experiments" / "fixture.yaml").write_text(
        yaml.safe_dump(experiment), encoding="utf-8"
    )
    (root / "docs" / "qwen38-runtime-manifest.json").write_text(
        json.dumps(runtime), encoding="utf-8"
    )
    for task in ("code", "json"):
        lines = [
            json.dumps({"id": f"{task}-{index}", "user": f"{task} prompt {index}"})
            for index in (1, 2)
        ]
        (root / "prompts" / task / "prompts.jsonl").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
    return root / "configs" / "experiments" / "fixture.yaml"


def records_at(out_dir):
    return [
        json.loads(line)
        for line in (out_dir / "fixture.jsonl").read_text(encoding="utf-8").splitlines()
    ]


def prepare(monkeypatch, tmp_path, **fixture_kwargs):
    FakeServer.reset()
    exp_path = write_fixture(tmp_path, **fixture_kwargs)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "VramMonitor", FakeMonitor)
    monkeypatch.setattr(
        runner,
        "inspect_runtime_artifacts",
        lambda models_cfg, experiment, runtime: {
            "wsl_distro": "extension",
            "engine_commit": ENGINE_COMMIT,
            "engine_version_line": "version: fixture build",
            "binary": {
                "path": runtime["binary_path"],
                "size_bytes": runtime["binary_size_bytes"],
                "sha256": runtime["binary_sha256"],
            },
            "models": {
                "qwen38": {
                    "path": "/ext/models/model.gguf", "size_bytes": 4,
                    "sha256": MODEL_SHA,
                }
            },
        },
    )
    monkeypatch.setattr(runner, "query_vram_mb", lambda: 100)
    monkeypatch.setattr(
        runner,
        "query_gpu_info",
        lambda: {
            "gpu_name": "fake",
            "driver_version": "1",
            "vram_total": "24000 MiB",
            "cuda_compatibility": "12.9",
        },
    )
    return exp_path


def test_two_epochs_restart_and_schedule_every_prompt_once(monkeypatch, tmp_path):
    exp_path = prepare(monkeypatch, tmp_path)
    out_dir = tmp_path / "out"

    written = run_experiment(exp_path, out_dir, server_factory=FakeServer)

    records = records_at(out_dir)
    assert written == 8
    assert FakeServer.starts == 2
    assert FakeServer.stops == 2
    assert FakeMonitor.intervals == [0.2] * 8
    assert all(instance.models_cfg["wsl"]["llama_server_bin"] == "/ext/llama-server"
               for instance in FakeServer.instances)
    assert all(instance.models_cfg["wsl"]["models_dir"] == "/ext/models"
               for instance in FakeServer.instances)
    assert all(record["cuda_compatibility"] == "12.9" for record in records)
    for epoch in (0, 1):
        assert sorted(
            (record["task"], record["prompt_id"])
            for record in records if record["epoch"] == epoch
        ) == [
            ("code", "code-1"), ("code", "code-2"),
            ("json", "json-1"), ("json", "json-2"),
        ]
    assert sum(user == "Say OK." for user, _, _ in FakeServer.chats) == 4


def test_request_and_load_failures_are_formal_records(monkeypatch, tmp_path):
    exp_path = prepare(monkeypatch, tmp_path, epochs=1, prompt_limit=1)
    out_dir = tmp_path / "out"
    FakeServer.fail_request = True

    assert run_experiment(exp_path, out_dir, server_factory=FakeServer) == 2
    request_records = records_at(out_dir)
    failed = [record for record in request_records if record["status"] == "error"]
    assert len(failed) == 1
    assert failed[0]["failure_stage"] == "request"
    assert failed[0]["launch"]["binary_path"] == "/ext/llama-server"

    load_out = tmp_path / "load-out"
    LoadFailServer.reset()
    assert run_experiment(exp_path, load_out, server_factory=LoadFailServer) == 1
    load_record = records_at(load_out)[0]
    assert load_record["failure_stage"] == "load"
    assert load_record["error_type"] == "RuntimeError"

    starts_after_first_failure = LoadFailServer.starts
    assert run_experiment(exp_path, load_out, server_factory=LoadFailServer) == 0
    assert LoadFailServer.starts == starts_after_first_failure

    init_out = tmp_path / "init-out"
    assert run_experiment(exp_path, init_out, server_factory=InitFailServer) == 1
    init_record = records_at(init_out)[0]
    assert init_record["failure_stage"] == "load"
    assert init_record["error"] == "construction exploded"


def test_confirmed_server_death_records_one_failure_with_stderr_and_stops(monkeypatch, tmp_path):
    exp_path = prepare(monkeypatch, tmp_path, epochs=2, prompt_limit=2)
    out_dir = tmp_path / "out"

    assert run_experiment(exp_path, out_dir, server_factory=CrashingServer) == 1

    records = records_at(out_dir)
    assert len(records) == 1
    assert records[0]["failure_stage"] == "server_death"
    assert records[0]["stderr_tail"] == "captured server assertion"
    assert CrashingServer.starts == 1
    assert CrashingServer.stops == 1


def test_dead_server_during_start_aborts_all_later_epochs_with_stderr(monkeypatch, tmp_path):
    exp_path = prepare(monkeypatch, tmp_path, epochs=2, prompt_limit=2)
    out_dir = tmp_path / "out"
    StartDeadServer.reset()

    assert run_experiment(exp_path, out_dir, server_factory=StartDeadServer) == 1

    records = records_at(out_dir)
    assert len(records) == 1
    assert records[0]["lifecycle_stage"] == "load"
    assert records[0]["failure_stage"] == "server_death"
    assert records[0]["stderr_tail"] == "captured server assertion"
    assert StartDeadServer.starts == 1
    assert StartDeadServer.stops == 1


@pytest.mark.parametrize(
    ("server_factory", "lifecycle_stage"),
    [(WarmupDeadServer, "warmup"), (PropsDeadServer, "props")],
)
def test_dead_server_during_lifecycle_aborts_without_cascade(
    monkeypatch, tmp_path, server_factory, lifecycle_stage
):
    exp_path = prepare(monkeypatch, tmp_path, epochs=2, prompt_limit=2)
    out_dir = tmp_path / "out"
    server_factory.reset()

    assert run_experiment(exp_path, out_dir, server_factory=server_factory) == 1

    records = records_at(out_dir)
    assert len(records) == 1
    assert records[0]["lifecycle_stage"] == lifecycle_stage
    assert records[0]["failure_stage"] == "server_death"
    assert records[0]["stderr_tail"] == "captured server assertion"
    assert server_factory.starts == 1
    assert server_factory.stops == 1


def test_alive_load_timeout_remains_load_and_continues_next_epoch(monkeypatch, tmp_path):
    exp_path = prepare(monkeypatch, tmp_path, epochs=2, prompt_limit=2)
    out_dir = tmp_path / "out"
    AliveLoadTimeoutServer.reset()

    assert run_experiment(exp_path, out_dir, server_factory=AliveLoadTimeoutServer) == 2

    records = records_at(out_dir)
    assert len(records) == 2
    assert [record["epoch"] for record in records] == [0, 1]
    assert all(record["lifecycle_stage"] == "load" for record in records)
    assert all(record["failure_stage"] == "load" for record in records)
    assert all(record["stderr_tail"] == "captured server assertion" for record in records)
    assert AliveLoadTimeoutServer.starts == 2
    assert AliveLoadTimeoutServer.stops == 2


def test_resume_identity_includes_runtime_provenance_hashes(monkeypatch, tmp_path):
    exp_path = prepare(monkeypatch, tmp_path, epochs=1, prompt_limit=1)
    out_dir = tmp_path / "out"

    assert run_experiment(exp_path, out_dir, server_factory=FakeServer) == 2
    assert run_experiment(exp_path, out_dir, server_factory=FakeServer) == 0
    first_ids = {record["run_id"] for record in records_at(out_dir)}

    manifest_path = tmp_path / "docs" / "qwen38-runtime-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["binary_sha256"] = "b" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert run_experiment(exp_path, out_dir, server_factory=FakeServer) == 2
    records = records_at(out_dir)
    assert len(records) == 4
    assert first_ids.isdisjoint(record["run_id"] for record in records[2:])


def test_context_prompt_repeats_and_trims_with_server_tokenize(monkeypatch, tmp_path):
    exp_path = prepare(
        monkeypatch, tmp_path, epochs=1, prompt_limit=1, context_target=128
    )
    out_dir = tmp_path / "out"

    assert run_experiment(exp_path, out_dir, server_factory=FakeServer) == 2

    measured_users = [user for user, _, _ in FakeServer.chats if user != "Say OK."]
    assert all(user.startswith(("code prompt 1", "json prompt 1")) for user in measured_users)
    # Total target reserves each task's output, 6-token system, and 64 template tokens.
    measured = [(user, max_tokens) for user, _, max_tokens in FakeServer.chats
                if user != "Say OK."]
    assert all(
        len(user.encode("utf-8")) <= 128 - max_tokens - 6 - 64
        for user, max_tokens in measured
    )
    assert all(len(user) > len("code prompt 1") for user in measured_users)


def test_context_actual_token_count_is_reused_after_success(monkeypatch, tmp_path):
    exp_path = prepare(
        monkeypatch, tmp_path, epochs=1, prompt_limit=1, context_target=128
    )
    out_dir = tmp_path / "out"

    assert run_experiment(
        exp_path, out_dir, server_factory=PostChatTokenizeFailServer
    ) == 2
    assert all(record["status"] == "ok" for record in records_at(out_dir))


def test_gpu_info_failure_is_a_formal_provenance_record(monkeypatch, tmp_path):
    exp_path = prepare(monkeypatch, tmp_path, epochs=1, prompt_limit=1)
    out_dir = tmp_path / "out"

    def fail_gpu_info():
        raise RuntimeError("gpu discovery failed")

    monkeypatch.setattr(runner, "query_gpu_info", fail_gpu_info)

    assert run_experiment(exp_path, out_dir, server_factory=FakeServer) == 1
    record = records_at(out_dir)[0]
    assert record["failure_stage"] == "gpu_info"
    assert record["engine_sha256"] == "a" * 64
    assert record["cuda_compatibility"] is None
    assert FakeServer.starts == 0


def test_baseline_vram_failure_is_not_mislabeled_as_model_load(monkeypatch, tmp_path):
    exp_path = prepare(monkeypatch, tmp_path, epochs=1, prompt_limit=1)
    out_dir = tmp_path / "out"

    def fail_vram():
        raise RuntimeError("baseline vram failed")

    monkeypatch.setattr(runner, "query_vram_mb", fail_vram)

    assert run_experiment(exp_path, out_dir, server_factory=FakeServer) == 1
    record = records_at(out_dir)[0]
    assert record["failure_stage"] == "vram_baseline"
    assert record["cuda_compatibility"] == "12.9"
    assert FakeServer.starts == 0


def test_zero_success_vram_sampling_never_writes_success(monkeypatch, tmp_path):
    exp_path = prepare(monkeypatch, tmp_path, epochs=1, prompt_limit=1)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(runner, "VramMonitor", ZeroSampleMonitor)

    assert run_experiment(exp_path, out_dir, server_factory=FakeServer) == 2
    records = records_at(out_dir)
    assert all(record["status"] == "error" for record in records)
    assert all(record["failure_stage"] == "vram_sampling" for record in records)
    assert all(record["cuda_compatibility"] == "12.9" for record in records)
    assert all(record.get("vram_peak_mb") != 0 for record in records)


def test_dead_server_during_tokenize_aborts_all_later_context_cells(monkeypatch, tmp_path):
    exp_path = prepare(
        monkeypatch, tmp_path, epochs=2, prompt_limit=2, context_target=128
    )
    out_dir = tmp_path / "out"
    TokenizeDeadServer.reset()

    assert run_experiment(exp_path, out_dir, server_factory=TokenizeDeadServer) == 1

    records = records_at(out_dir)
    assert len(records) == 1
    assert records[0]["failure_stage"] == "server_death"
    assert records[0]["stderr_tail"] == "captured server assertion"
    assert TokenizeDeadServer.starts == 1
    assert TokenizeDeadServer.stops == 1


def test_cli_returns_nonzero_for_preserved_failure_record(monkeypatch, tmp_path):
    exp_path = prepare(monkeypatch, tmp_path, epochs=1, prompt_limit=1)
    out_dir = tmp_path / "out"
    runner_commit = runner._runner_commit()

    def fake_run(experiment_path, result_dir):
        result_dir.mkdir(parents=True)
        (result_dir / "fixture.jsonl").write_text(json.dumps({
            "experiment": "fixture", "runner_commit": runner_commit,
            "status": "error", "failure_stage": "request",
        }) + "\n", encoding="utf-8")
        return 1

    monkeypatch.setattr(runner, "run_experiment", fake_run)

    assert runner.main([
        "--experiment", str(exp_path), "--out-dir", str(out_dir)
    ]) == 1


def test_smoke_gate_requires_nonempty_outputs_and_active_mtp_but_allows_ngram_zero():
    experiment = {"name": "qwen38_smoke", "configs": [
        {"id": "base", "spec_type": "none"},
        {"id": "mtp", "spec_type": "draft-mtp"},
        {"id": "ngram", "spec_type": "ngram-mod"},
    ]}
    commit = "runner"
    records = [
        {"experiment": "qwen38_smoke", "runner_commit": commit, "status": "ok",
         "config_id": "base", "spec_type": "none", "content": "ok",
         "predicted_per_second": 10.0},
        {"experiment": "qwen38_smoke", "runner_commit": commit, "status": "ok",
         "config_id": "mtp", "spec_type": "draft-mtp", "content": "ok",
         "predicted_per_second": 20.0, "draft_n": 3, "draft_n_accepted": 2},
        {"experiment": "qwen38_smoke", "runner_commit": commit, "status": "ok",
         "config_id": "ngram", "spec_type": "ngram-mod", "content": "ok",
         "predicted_per_second": 12.0, "draft_n": 0, "draft_n_accepted": 0},
    ]

    assert runner._run_result_errors(experiment, records, commit) == []
    records[0]["content"] = ""
    records[1]["draft_n"] = 0
    errors = runner._run_result_errors(experiment, records, commit)
    assert any("empty output" in error for error in errors)
    assert any("active MTP" in error for error in errors)


def test_smoke_gate_rejects_only_valid_mtp_record_without_baseline_or_ngram():
    experiment = {"name": "qwen38_smoke", "configs": [
        {"id": "base", "spec_type": "none"},
        {"id": "mtp", "spec_type": "draft-mtp"},
        {"id": "ngram", "spec_type": "ngram-mod"},
    ]}
    records = [{
        "experiment": "qwen38_smoke", "runner_commit": "runner", "status": "ok",
        "config_id": "mtp", "spec_type": "draft-mtp", "content": "ok",
        "predicted_per_second": 20.0, "draft_n": 3, "draft_n_accepted": 2,
    }]

    errors = runner._run_result_errors(experiment, records, "runner")

    assert any("base" in error for error in errors)
    assert any("ngram" in error for error in errors)
    assert any("baseline" in error for error in errors)
    assert any("ngram smoke" in error for error in errors)


@pytest.mark.parametrize("missing_config", ["base", "mtp", "ngram"])
def test_smoke_gate_requires_usable_success_for_every_configured_smoke_config(
    missing_config
):
    experiment = {"name": "qwen38_smoke", "configs": [
        {"id": "base", "spec_type": "none"},
        {"id": "mtp", "spec_type": "draft-mtp"},
        {"id": "ngram", "spec_type": "ngram-mod"},
    ]}
    records = [
        {"experiment": "qwen38_smoke", "runner_commit": "runner", "status": "ok",
         "config_id": "base", "spec_type": "none", "content": "ok",
         "predicted_per_second": 10.0},
        {"experiment": "qwen38_smoke", "runner_commit": "runner", "status": "ok",
         "config_id": "mtp", "spec_type": "draft-mtp", "content": "ok",
         "predicted_per_second": 20.0, "draft_n": 3, "draft_n_accepted": 2},
        {"experiment": "qwen38_smoke", "runner_commit": "runner", "status": "ok",
         "config_id": "ngram", "spec_type": "ngram-mod", "content": "ok",
         "predicted_per_second": 12.0, "draft_n": 0, "draft_n_accepted": 0},
    ]
    records = [record for record in records if record["config_id"] != missing_config]

    errors = runner._run_result_errors(experiment, records, "runner")

    assert any(missing_config in error for error in errors)
