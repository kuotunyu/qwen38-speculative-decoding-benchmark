"""Static and runtime validation for method-v2 extension experiments."""

from __future__ import annotations

import re
import subprocess


SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
QWEN38_SPEC_TYPES = {"none", "draft-mtp", "ngram-mod"}
EXPLICIT_SERVER_OPTIONS = {
    "parallel": 1,
    "jinja": True,
    "flash_attn": True,
    "kv_cache_type": "q8_0",
    "fit": False,
    "no_mmproj": True,
    "n_gpu_layers": 999,
}


def _config_errors(models_cfg: dict, experiment: dict) -> list[str]:
    errors: list[str] = []
    if experiment.get("method_version") != 2:
        errors.append("method_version must be 2")
    if experiment.get("engine") != "llamacpp":
        errors.append("extension experiments require engine llamacpp")
    if not isinstance(experiment.get("epochs"), int) or experiment.get("epochs", 0) < 1:
        errors.append("epochs must be a positive integer")
    if not isinstance(experiment.get("schedule_seed"), int):
        errors.append("schedule_seed must be an integer")
    if experiment.get("restart_each_epoch") is not True:
        errors.append("restart_each_epoch must be true")
    if not experiment.get("tasks"):
        errors.append("tasks must not be empty")

    known_models = models_cfg.get("models", {})
    for config in experiment.get("configs", []):
        config_id = config.get("id", "<missing-id>")
        model_key = config.get("model")
        model = known_models.get(model_key)
        if model is None:
            errors.append(f"{config_id}: unknown model {model_key!r}")
            continue

        server = config.get("server")
        if not isinstance(server, dict):
            errors.append(f"{config_id}: server options must be explicit")
            server = {}
        for option, expected in EXPLICIT_SERVER_OPTIONS.items():
            if option not in server:
                errors.append(f"{config_id}: missing explicit server option {option}")
            elif server[option] != expected:
                errors.append(
                    f"{config_id}: server {option} must be {expected!r}, got {server[option]!r}"
                )

        target_tokens = config.get(
            "context_target_tokens", experiment.get("context_target_tokens")
        )
        expected_ctx = target_tokens if target_tokens is not None else 8192
        if server.get("ctx_size") != expected_ctx:
            errors.append(
                f"{config_id}: server ctx_size must be {expected_ctx!r}, "
                f"got {server.get('ctx_size')!r}"
            )

        spec_type = config.get("spec_type", "none")
        draft_model = config.get("draft_model")
        if model.get("family") == "qwen38":
            if spec_type not in QWEN38_SPEC_TYPES:
                errors.append("Qwen3.8 may use only none, draft-mtp, or ngram-mod")
            if draft_model is not None:
                errors.append("Qwen3.8 must not use a separate draft model")
            if spec_type == "draft-mtp" and config.get("spec_n_max") != 3:
                errors.append(f"{config_id}: Qwen3.8 draft-mtp spec_n_max must be 3")
        if spec_type == "ngram-mod" and draft_model is not None:
            errors.append(f"{config_id}: ngram-mod must not use a draft model")

    return errors


def validate_config(models_cfg: dict, experiment: dict) -> list[str]:
    """Validate schema and method invariants without touching external files."""

    return _config_errors(models_cfg, experiment)


def validate_manifest(
    models_cfg: dict, experiment: dict, runtime: dict
) -> list[str]:
    """Return every schema or pinned-runtime mismatch that blocks execution."""

    errors = _config_errors(models_cfg, experiment)
    expected_runtime = models_cfg.get("extension_runtime", {})

    expected_distro = expected_runtime.get("distro")
    if runtime.get("wsl_distro") != expected_distro:
        errors.append(
            "runtime manifest WSL distro mismatch: "
            f"expected {expected_distro!r}, got {runtime.get('wsl_distro')!r}"
        )

    expected_commit = expected_runtime.get("engine_commit")
    if runtime.get("engine_commit") != expected_commit:
        errors.append(
            "engine commit mismatch: "
            f"expected {expected_commit!r}, got {runtime.get('engine_commit')!r}"
        )
    expected_tag = expected_runtime.get("engine_tag")
    if runtime.get("engine_tag") != expected_tag:
        errors.append(
            f"engine tag mismatch: expected {expected_tag!r}, got {runtime.get('engine_tag')!r}"
        )
    expected_binary = expected_runtime.get("llama_server_bin")
    if runtime.get("binary_path") != expected_binary:
        errors.append(
            "engine binary path mismatch: "
            f"expected {expected_binary!r}, got {runtime.get('binary_path')!r}"
        )
    if not SHA256_RE.fullmatch(str(runtime.get("binary_sha256", ""))):
        errors.append("runtime manifest is missing a valid binary SHA256")
    expected_source = expected_runtime.get("llama_cpp_source")
    if runtime.get("engine_source_path") != expected_source:
        errors.append(
            "engine source path mismatch: "
            f"expected {expected_source!r}, got {runtime.get('engine_source_path')!r}"
        )

    runtime_models = runtime.get("models")
    if not isinstance(runtime_models, dict):
        runtime_models = {}
    configured_model_keys = {
        key
        for config in experiment.get("configs", [])
        for key in (config.get("model"), config.get("draft_model"))
        if key
    }
    for model_key in sorted(configured_model_keys):
        expected_model = models_cfg.get("models", {}).get(model_key, {})
        actual_model = runtime_models.get(model_key, {})
        actual_sha = actual_model.get("sha256")
        if not SHA256_RE.fullmatch(str(actual_sha or "")):
            errors.append(f"runtime manifest is missing a valid {model_key} model SHA256")
        expected_sha = expected_model.get("sha256")
        if not SHA256_RE.fullmatch(str(expected_sha or "")):
            errors.append(f"models config is missing a valid {model_key} expected SHA256")
        elif actual_sha != expected_sha:
            errors.append(
                f"{model_key} model SHA256 mismatch: expected {expected_sha}, got {actual_sha}"
            )

        for field in ("size_bytes", "revision"):
            expected_value = expected_model.get(field)
            if expected_value is not None and actual_model.get(field) != expected_value:
                errors.append(
                    f"{model_key} {field} mismatch: expected {expected_value!r}, "
                    f"got {actual_model.get(field)!r}"
                )

        expected_root = expected_model.get(
            "models_dir", expected_runtime.get("models_dir")
        )
        expected_path = f"{expected_root}/{expected_model.get('file')}"
        if actual_model.get("path") != expected_path:
            errors.append(
                f"{model_key} model path mismatch: expected {expected_path!r}, "
                f"got {actual_model.get('path')!r}"
            )

    return errors


def _referenced_model_keys(experiment: dict) -> list[str]:
    return sorted({
        key
        for config in experiment.get("configs", [])
        for key in (config.get("model"), config.get("draft_model"))
        if key
    })


def inspect_runtime_artifacts(
    models_cfg: dict,
    experiment: dict,
    runtime: dict,
    *,
    run=subprocess.run,
) -> dict:
    """Hash every referenced WSL artifact once and inventory the pinned engine."""

    distro = models_cfg.get("extension_runtime", {}).get("distro")
    binary = runtime.get("binary_path")
    source = runtime.get("engine_source_path")
    model_keys = _referenced_model_keys(experiment)
    arguments = [binary, source]
    for model_key in model_keys:
        arguments.extend([model_key, runtime.get("models", {}).get(model_key, {}).get("path")])
    if not all(isinstance(value, str) and value for value in arguments):
        raise RuntimeError("runtime manifest is missing an artifact path required for inspection")

    program = r'''set -euo pipefail
binary="$1"
source="$2"
shift 2
test -x "$binary"
test -d "$source/.git"
printf 'ENGINE_COMMIT\t%s\n' "$(git -C "$source" rev-parse HEAD)"
printf 'ENGINE_VERSION\t%s\n' "$("$binary" --version 2>&1 | head -n 1)"
printf 'BINARY\t%s\t%s\t%s\n' "$binary" "$(stat -c '%s' -- "$binary")" "$(sha256sum -- "$binary" | awk '{print $1}')"
while [ "$#" -gt 0 ]; do
    key="$1"
    path="$2"
    shift 2
    test -f "$path"
    printf 'MODEL\t%s\t%s\t%s\t%s\n' "$key" "$path" "$(stat -c '%s' -- "$path")" "$(sha256sum -- "$path" | awk '{print $1}')"
done
'''
    completed = run(
        ["wsl.exe", "-d", distro, "-e", "bash", "-lc", program, "--", *arguments],
        capture_output=True,
        text=True,
        timeout=3600,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"WSL artifact inspection failed: {detail}")

    observed = {"wsl_distro": distro, "models": {}}
    for line in completed.stdout.splitlines():
        fields = line.split("\t")
        if fields[0] == "ENGINE_COMMIT" and len(fields) == 2:
            observed["engine_commit"] = fields[1]
        elif fields[0] == "ENGINE_VERSION" and len(fields) == 2:
            observed["engine_version_line"] = fields[1]
        elif fields[0] == "BINARY" and len(fields) == 4:
            observed["binary"] = {
                "path": fields[1], "size_bytes": int(fields[2]), "sha256": fields[3],
            }
        elif fields[0] == "MODEL" and len(fields) == 5:
            observed["models"][fields[1]] = {
                "path": fields[2], "size_bytes": int(fields[3]), "sha256": fields[4],
            }
        else:
            raise RuntimeError(f"unrecognized WSL artifact inspection output: {line!r}")
    return observed


def validate_observed_runtime(
    models_cfg: dict, experiment: dict, runtime: dict, observed: dict
) -> list[str]:
    """Compare read-only WSL observations to the frozen runtime manifest."""

    errors: list[str] = []
    expected_distro = models_cfg.get("extension_runtime", {}).get("distro")
    if observed.get("wsl_distro") != expected_distro:
        errors.append(
            f"observed WSL distro mismatch: expected {expected_distro!r}, "
            f"got {observed.get('wsl_distro')!r}"
        )
    if observed.get("engine_commit") != runtime.get("engine_commit"):
        errors.append(
            "observed engine commit mismatch: "
            f"expected {runtime.get('engine_commit')!r}, got {observed.get('engine_commit')!r}"
        )
    expected_version = f"version: {runtime.get('engine_version')}"
    if observed.get("engine_version_line") != expected_version:
        errors.append(
            "observed engine version mismatch: "
            f"expected {expected_version!r}, got {observed.get('engine_version_line')!r}"
        )

    expected_binary = {
        "path": runtime.get("binary_path"),
        "size_bytes": runtime.get("binary_size_bytes"),
        "sha256": runtime.get("binary_sha256"),
    }
    actual_binary = observed.get("binary") if isinstance(observed.get("binary"), dict) else {}
    for field, label in (("path", "path"), ("size_bytes", "size"), ("sha256", "SHA256")):
        if actual_binary.get(field) != expected_binary[field]:
            errors.append(
                f"observed engine binary {label} mismatch: expected "
                f"{expected_binary[field]!r}, got {actual_binary.get(field)!r}"
            )

    runtime_models = runtime.get("models") if isinstance(runtime.get("models"), dict) else {}
    observed_models = observed.get("models") if isinstance(observed.get("models"), dict) else {}
    for model_key in _referenced_model_keys(experiment):
        expected = runtime_models.get(model_key, {})
        actual = observed_models.get(model_key, {})
        for field, label in (("path", "path"), ("size_bytes", "size"), ("sha256", "SHA256")):
            if actual.get(field) != expected.get(field):
                errors.append(
                    f"observed {model_key} model {label} mismatch: expected "
                    f"{expected.get(field)!r}, got {actual.get(field)!r}"
                )
    return errors
