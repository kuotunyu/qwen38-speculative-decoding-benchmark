from scripts.extension.preflight import (
    inspect_runtime_artifacts,
    validate_manifest,
    validate_observed_runtime,
)


MODEL_SHA = "e103abf9d914d1d7b2f2592f055f2759a71195c350a01c135f71aaae86bca52b"
ENGINE_COMMIT = "70adb1b4cea5ee39f867792c78dc59320921eda7"


def models():
    return {
        "extension_runtime": {
            "distro": "Ubuntu-bench",
            "llama_server_bin": "/opt/llama-server",
            "llama_cpp_source": "/src/llama.cpp",
            "engine_commit": ENGINE_COMMIT,
            "engine_tag": "b10588",
            "models_dir": "/models",
            "runtime_manifest": "docs/qwen38-runtime-manifest.json",
        },
        "server": {
            "host": "127.0.0.1",
            "port": 18080,
            "ctx_size": 8192,
            "n_gpu_layers": 999,
        },
        "models": {
            "qwen38": {
                "repo": "bartowski/Qwen3.8-27B-GGUF",
                "revision": "f0eec4a4bb4975114a030d048952d83c0a53c034",
                "file": "Qwen3.8-27B-Q4_K_M.gguf",
                "models_dir": "/models-qwen38",
                "size_bytes": 17772537440,
                "sha256": MODEL_SHA,
                "family": "qwen38",
            },
            "qwen3-06b-q8": {"file": "draft.gguf", "family": "qwen3"},
        },
    }


def experiment(spec_type="none", draft_model=None, server=None):
    config = {
        "id": "qwen38-base-t0",
        "model": "qwen38",
        "spec_type": spec_type,
        "sampling": "t0",
        "server": server if server is not None else {
            "ctx_size": 8192,
            "n_gpu_layers": 999,
            "parallel": 1,
            "jinja": True,
            "flash_attn": True,
            "kv_cache_type": "q8_0",
            "fit": False,
            "no_mmproj": True,
        },
    }
    if draft_model:
        config["draft_model"] = draft_model
    return {
        "name": "test",
        "engine": "llamacpp",
        "method_version": 2,
        "tasks": ["code"],
        "epochs": 2,
        "schedule_seed": 20260823,
        "restart_each_epoch": True,
        "configs": [config],
    }


def runtime():
    return {
        "wsl_distro": "Ubuntu-bench",
        "engine_commit": ENGINE_COMMIT,
        "engine_tag": "b10588",
        "binary_path": "/opt/llama-server",
        "binary_size_bytes": 123,
        "binary_sha256": "a" * 64,
        "engine_source_path": "/src/llama.cpp",
        "engine_version": "0.2.0-dev (build 10588, commit 70adb1b4c)",
        "models": {
            "qwen38": {
                "path": "/models-qwen38/Qwen3.8-27B-Q4_K_M.gguf",
                "sha256": MODEL_SHA,
                "size_bytes": 17772537440,
                "revision": "f0eec4a4bb4975114a030d048952d83c0a53c034",
            }
        },
    }


def observed_runtime():
    return {
        "wsl_distro": "Ubuntu-bench",
        "engine_commit": ENGINE_COMMIT,
        "engine_version_line": "version: 0.2.0-dev (build 10588, commit 70adb1b4c)",
        "binary": {
            "path": "/opt/llama-server", "size_bytes": 123, "sha256": "a" * 64,
        },
        "models": {
            "qwen38": {
                "path": "/models-qwen38/Qwen3.8-27B-Q4_K_M.gguf",
                "size_bytes": 17772537440,
                "sha256": MODEL_SHA,
            }
        },
    }


def test_qwen38_preflight_rejects_legacy_draft_model():
    errors = validate_manifest(
        models(),
        experiment(spec_type="draft-simple", draft_model="qwen3-06b-q8"),
        runtime(),
    )

    assert "Qwen3.8 may use only none, draft-mtp, or ngram-mod" in errors
    assert "Qwen3.8 must not use a separate draft model" in errors


def test_preflight_rejects_engine_hash_mismatch():
    errors = validate_manifest(
        models(), experiment(), {**runtime(), "engine_commit": "wrong"}
    )

    assert any("engine commit" in error for error in errors)


def test_preflight_reports_every_missing_runtime_hash():
    broken = runtime()
    broken.pop("binary_sha256")
    broken["models"]["qwen38"].pop("sha256")

    errors = validate_manifest(models(), experiment(), broken)

    assert any("binary SHA256" in error for error in errors)
    assert any("qwen38 model SHA256" in error for error in errors)


def test_qwen38_requires_every_explicit_server_option():
    incomplete = {
        "ctx_size": 8192,
        "parallel": 1,
        "jinja": True,
    }

    errors = validate_manifest(models(), experiment(server=incomplete), runtime())

    assert any("flash_attn" in error for error in errors)
    assert any("kv_cache_type" in error for error in errors)
    assert any("fit" in error for error in errors)
    assert any("no_mmproj" in error for error in errors)
    assert any("n_gpu_layers" in error for error in errors)


def test_qwen38_rejects_wrong_explicit_server_values_and_mtp_length():
    wrong_server = {
        "ctx_size": 4096,
        "n_gpu_layers": 42,
        "parallel": 2,
        "jinja": False,
        "flash_attn": False,
        "kv_cache_type": "f16",
        "fit": True,
        "no_mmproj": False,
    }
    exp = experiment(spec_type="draft-mtp", server=wrong_server)
    exp["configs"][0]["spec_n_max"] = 4

    errors = validate_manifest(models(), exp, runtime())

    assert any("ctx_size" in error for error in errors)
    assert any("parallel" in error for error in errors)
    assert any("spec_n_max" in error for error in errors)
    assert len(errors) >= 9


def test_valid_qwen38_manifest_has_no_errors():
    assert validate_manifest(models(), experiment(), runtime()) == []


def test_observed_runtime_rejects_missing_or_mismatched_engine_and_model_artifacts():
    observed = observed_runtime()
    observed["engine_commit"] = "wrong"
    observed["binary"]["sha256"] = "b" * 64
    observed["models"]["qwen38"]["size_bytes"] -= 1

    errors = validate_observed_runtime(models(), experiment(), runtime(), observed)

    assert any("observed engine commit" in error for error in errors)
    assert any("observed engine binary SHA256" in error for error in errors)
    assert any("observed qwen38 model size" in error for error in errors)


def test_observed_runtime_rejects_wrong_distro_and_version():
    observed = observed_runtime()
    observed["wsl_distro"] = "Ubuntu"
    observed["engine_version_line"] = "version: build 999"

    errors = validate_observed_runtime(models(), experiment(), runtime(), observed)

    assert any("WSL distro" in error for error in errors)
    assert any("engine version" in error for error in errors)


def test_runtime_inspection_hashes_referenced_artifacts_once_in_pinned_distro():
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        stdout = "\n".join([
            f"ENGINE_COMMIT\t{ENGINE_COMMIT}",
            "ENGINE_VERSION\tversion: 0.2.0-dev (build 10588, commit 70adb1b4c)",
            f"BINARY\t/opt/llama-server\t123\t{'a' * 64}",
            f"MODEL\tqwen38\t/models-qwen38/Qwen3.8-27B-Q4_K_M.gguf\t17772537440\t{MODEL_SHA}",
        ]) + "\n"
        return type("Completed", (), {
            "returncode": 0, "stdout": stdout, "stderr": "",
        })()

    observed = inspect_runtime_artifacts(models(), experiment(), runtime(), run=fake_run)

    assert len(calls) == 1
    assert calls[0][0][:4] == ["wsl.exe", "-d", "Ubuntu-bench", "-e"]
    assert observed == observed_runtime()
