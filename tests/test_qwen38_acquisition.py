import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import download_qwen38


ROOT = Path(__file__).resolve().parent.parent
WSL_DISTRO = "Ubuntu-bench"
WSL_PROBE_TIMEOUT_SECONDS = 10
MODEL_DESTINATION = "/home/benchmark-user/models/specdec-qwen38/Qwen3.8-27B-Q4_K_M.gguf"
ENGINE_SOURCE = "/home/benchmark-user/llm-bench/llama.cpp-qwen38-b10588"
ENGINE_BUILD = f"{ENGINE_SOURCE}/build"
ENGINE_BINARY = f"{ENGINE_BUILD}/bin/llama-server"


def _run_json(command: list[str]) -> dict:
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=True)
    assert result.stderr == ""
    return json.loads(result.stdout)


def _require_pinned_wsl_distro() -> None:
    if shutil.which("wsl.exe") is None:
        pytest.skip("wsl.exe is unavailable; WSL side-effect integration is skipped")

    command = ["wsl.exe", "-d", WSL_DISTRO, "-e", "bash", "-lc", ":"]
    try:
        result = subprocess.run(
            command,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            check=False,
            timeout=WSL_PROBE_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        pytest.skip(
            f"pinned WSL distro {WSL_DISTRO} probe timed out after "
            f"{WSL_PROBE_TIMEOUT_SECONDS}s"
        )
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit code {result.returncode}"
        pytest.skip(f"pinned WSL distro {WSL_DISTRO} is unavailable: {detail}")


def _wsl_path_state(paths: list[str]) -> list[str]:
    _require_pinned_wsl_distro()

    command = "for path in \"$@\"; do test -e \"$path\" && printf 'present\\n' || printf 'absent\\n'; done"
    result = subprocess.run(
        ["wsl.exe", "-d", WSL_DISTRO, "-e", "bash", "-lc", command, "--", *paths],
        text=True,
        capture_output=True,
        check=True,
    )
    return result.stdout.splitlines()


def test_wsl_path_state_skips_when_wsl_executable_is_missing(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda executable: None)

    def unexpected_run(*args, **kwargs):
        raise AssertionError("subprocess must not run without wsl.exe")

    monkeypatch.setattr(subprocess, "run", unexpected_run)

    with pytest.raises(pytest.skip.Exception, match="WSL"):
        _wsl_path_state([MODEL_DESTINATION])


def test_wsl_path_state_skips_when_pinned_distro_probe_fails(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda executable: "wsl.exe")

    def failed_probe(command, **kwargs):
        if kwargs["check"]:
            raise subprocess.CalledProcessError(
                1, command, stderr="Ubuntu-bench is not installed"
            )
        return subprocess.CompletedProcess(
            command, 1, stdout="", stderr="Ubuntu-bench is not installed"
        )

    monkeypatch.setattr(subprocess, "run", failed_probe)

    with pytest.raises(pytest.skip.Exception, match="Ubuntu-bench"):
        _wsl_path_state([MODEL_DESTINATION])


def test_wsl_path_state_probes_exact_pinned_distro_with_timeout(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda executable: "wsl.exe")
    monkeypatch.setenv("CI", "true")
    calls = []

    def available_distro(command, **kwargs):
        calls.append((command, kwargs))
        if len(calls) == 1:
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(command, 0, stdout="absent\n", stderr="")

    monkeypatch.setattr(subprocess, "run", available_distro)

    assert _wsl_path_state([MODEL_DESTINATION]) == ["absent"]
    assert calls[0][0] == [
        "wsl.exe",
        "-d",
        "Ubuntu-bench",
        "-e",
        "bash",
        "-lc",
        ":",
    ]
    assert calls[0][1]["check"] is False
    assert calls[0][1]["timeout"] == 10
    assert calls[0][1]["encoding"] == "utf-8"
    assert calls[0][1]["errors"] == "replace"


def test_wsl_path_state_skips_when_pinned_distro_probe_times_out(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda executable: "wsl.exe")

    def timed_out_probe(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs.get("timeout", 0))

    monkeypatch.setattr(subprocess, "run", timed_out_probe)

    with pytest.raises(pytest.skip.Exception, match="timed out"):
        _wsl_path_state([MODEL_DESTINATION])


def test_wsl_path_state_does_not_skip_filesystem_command_failures(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda executable: "wsl.exe")
    calls = 0

    def probe_then_fail(command, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        raise subprocess.CalledProcessError(1, command, stderr="filesystem check failed")

    monkeypatch.setattr(subprocess, "run", probe_then_fail)

    with pytest.raises(subprocess.CalledProcessError) as error:
        _wsl_path_state([MODEL_DESTINATION])
    assert error.value.stderr == "filesystem check failed"


def test_model_dry_run_reports_exact_pinned_artifact():
    payload = _run_json([sys.executable, "scripts/download_qwen38.py", "--dry-run"])

    assert payload == {
        "mode": "dry-run",
        "wsl_distro": WSL_DISTRO,
        "repository": "bartowski/Qwen3.8-27B-GGUF",
        "revision": "f0eec4a4bb4975114a030d048952d83c0a53c034",
        "filename": "Qwen3.8-27B-Q4_K_M.gguf",
        "url": (
            "https://huggingface.co/bartowski/Qwen3.8-27B-GGUF/resolve/"
            "f0eec4a4bb4975114a030d048952d83c0a53c034/Qwen3.8-27B-Q4_K_M.gguf"
        ),
        "destination": MODEL_DESTINATION,
        "expected_bytes": 17772537440,
        "sha256": "e103abf9d914d1d7b2f2592f055f2759a71195c350a01c135f71aaae86bca52b",
    }


def test_model_dry_run_has_no_wsl_side_effects():
    before = _wsl_path_state([MODEL_DESTINATION])

    _run_json([sys.executable, "scripts/download_qwen38.py", "--dry-run"])

    assert _wsl_path_state([MODEL_DESTINATION]) == before


def test_engine_dry_run_reports_isolated_pinned_build():
    payload = _run_json(["pwsh", "-NoProfile", "-File", "scripts/setup_qwen38_engine.ps1", "-DryRun"])

    assert payload == {
        "mode": "dry-run",
        "wsl_distro": WSL_DISTRO,
        "repository": "https://github.com/ggml-org/llama.cpp.git",
        "tag": "b10588",
        "commit": "70adb1b4cea5ee39f867792c78dc59320921eda7",
        "source_path": ENGINE_SOURCE,
        "build_path": ENGINE_BUILD,
        "binary_path": ENGINE_BINARY,
        "cmake_args": [
            "-S",
            ENGINE_SOURCE,
            "-B",
            ENGINE_BUILD,
            "-DCMAKE_BUILD_TYPE=Release",
            "-DGGML_CUDA=ON",
            "-DCMAKE_CUDA_ARCHITECTURES=89",
        ],
        "source_must_be_clean": True,
        "existing_build_policy": "verify-cache-and-binary-version",
    }


def test_engine_dry_run_has_no_wsl_side_effects():
    paths = [ENGINE_SOURCE, ENGINE_BUILD, ENGINE_BINARY]
    before = _wsl_path_state(paths)

    _run_json(["pwsh", "-NoProfile", "-File", "scripts/setup_qwen38_engine.ps1", "-DryRun"])

    assert _wsl_path_state(paths) == before


def test_engine_build_exposes_wsl_cuda_compiler_before_cmake():
    script = (ROOT / "scripts" / "setup_qwen38_engine.ps1").read_text(encoding="utf-8")

    assert "export PATH=/usr/local/cuda/bin:$PATH" in script
    assert script.index("export PATH=/usr/local/cuda/bin:$PATH") < script.index(
        'cmake -S "$source_path"'
    )


def test_complete_valid_part_is_published_without_resuming_download():
    action = download_qwen38.existing_part_action(
        exists=True,
        actual_bytes=17772537440,
        actual_sha256="e103abf9d914d1d7b2f2592f055f2759a71195c350a01c135f71aaae86bca52b",
    )

    assert action == "publish"
    command = download_qwen38.download_command()
    assert command.index('if [ -e "$part" ] && verify_file "$part"; then') < command.index(
        'curl --fail --location --continue-at - --output "$part" "$url"'
    )


def test_incomplete_or_wrong_part_resumes_download():
    action = download_qwen38.existing_part_action(
        exists=True,
        actual_bytes=17772537439,
        actual_sha256="e103abf9d914d1d7b2f2592f055f2759a71195c350a01c135f71aaae86bca52b",
    )

    assert action == "resume"
