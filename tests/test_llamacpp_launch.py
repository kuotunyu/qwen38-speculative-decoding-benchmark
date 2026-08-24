import inspect
import io
import shlex
import threading

import httpx

from scripts.engines.llamacpp import LlamaCppServer, _draft_counters


def config():
    return {
        "wsl": {
            "distro": "Ubuntu",
            "llama_server_bin": "/bin/llama-server",
            "models_dir": "/models",
        },
        "server": {
            "host": "127.0.0.1",
            "port": 18080,
            "n_gpu_layers": 999,
            "ctx_size": 4096,
        },
        "models": {
            "qwen3": {"file": "qwen3.gguf", "family": "qwen"},
            "qwen38": {"file": "qwen38.gguf", "family": "qwen"},
            "draft": {"file": "draft.gguf", "family": "qwen"},
            "rooted": {
                "file": "rooted.gguf",
                "family": "qwen",
                "models_dir": "/models-qwen38",
            },
        },
    }


def test_qwen38_launch_is_single_slot_text_only_and_explicit():
    server = LlamaCppServer(
        config(), "qwen38", spec_type="draft-mtp", ctx_size=8192,
        parallel=1, jinja=True, flash_attn=True, kv_cache_type="q8_0",
        fit=False, no_mmproj=True,
    )

    assert server.args == [
        "/bin/llama-server", "-m", "/models/qwen38.gguf", "--host", "127.0.0.1",
        "--port", "18080", "-ngl", "999", "-c", "8192", "--no-webui",
        "--spec-type", "draft-mtp", "--parallel", "1", "--jinja", "--flash-attn",
        "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--fit", "off",
        "--no-mmproj",
    ]


def test_server_start_allows_a_cold_large_model_load():
    timeout = inspect.signature(LlamaCppServer.start).parameters["timeout"].default

    assert timeout >= 600.0


def test_server_stderr_is_continuously_drained_into_a_bounded_tail():
    server = LlamaCppServer(config(), "qwen38")
    stream = io.StringIO("".join(f"line-{index}\n" for index in range(250)))

    server._start_stderr_drain(stream)
    server._stderr_thread.join(timeout=2)

    lines = server.stderr_tail().splitlines()
    assert not server._stderr_thread.is_alive()
    assert len(lines) == 200
    assert lines[0] == "line-50"
    assert lines[-1] == "line-249"


def test_stop_terminates_process_and_cleans_stderr_drain(monkeypatch):
    class FakeProcess:
        def __init__(self):
            self.stderr = io.StringIO("")
            self.terminated = False
            self.waited = False

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout):
            self.waited = True

        def kill(self):
            raise AssertionError("graceful wait should not need kill")

    server = LlamaCppServer(config(), "qwen38")
    process = FakeProcess()
    server.proc = process
    server._stderr_thread = threading.Thread(target=lambda: None)
    server._stderr_thread.start()
    terminated_linux_pids = []
    server._linux_pid = 4321
    monkeypatch.setattr(
        server, "_terminate_linux_process", terminated_linux_pids.append
    )

    server.stop()

    assert terminated_linux_pids == [4321]
    assert not process.terminated
    assert process.waited
    assert process.stderr.closed
    assert server.proc is None
    assert server._stderr_thread is None


def test_linux_termination_targets_only_launched_pid_in_pinned_distro(monkeypatch):
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr("subprocess.run", fake_run)
    server = LlamaCppServer(config(), "qwen38")

    server._terminate_linux_process(4321)

    assert commands[0][:4] == ["wsl.exe", "-d", "Ubuntu", "-e"]
    assert commands[0][-4:-1] == ["--", "4321", "/bin/llama-server"]
    assert "pkill" not in " ".join(commands[0])


def test_stop_recovers_published_pid_when_start_failed_before_assignment(monkeypatch):
    class FakeProcess:
        stderr = io.StringIO("")

        def poll(self):
            return None

        def wait(self, timeout):
            return 0

        def terminate(self):
            raise AssertionError("published Linux PID must be used")

        def kill(self):
            raise AssertionError("exact Linux termination should finish")

    server = LlamaCppServer(config(), "qwen38")
    server.proc = FakeProcess()
    terminated = []
    monkeypatch.setattr(server, "_read_published_linux_pid", lambda: 9876)
    monkeypatch.setattr(server, "_terminate_linux_process", terminated.append)

    server.stop()

    assert terminated == [9876]


def test_legacy_launch_contract_is_unchanged():
    server = LlamaCppServer(config(), "qwen3", spec_type="none")

    assert server.args == [
        "/bin/llama-server", "-m", "/models/qwen3.gguf", "--host", "127.0.0.1",
        "--port", "18080", "-ngl", "999", "-c", "4096", "--no-webui",
    ]
    assert "--parallel" not in server.args
    assert "--fit" not in server.args


def test_explicit_parallel_does_not_remove_an_existing_draft_model():
    server = LlamaCppServer(config(), "qwen3", draft_key="draft", parallel=1)

    assert server.args[server.args.index("-md") + 1] == "/models/draft.gguf"
    assert server.args[server.args.index("--parallel") + 1] == "1"


def test_explicit_gpu_layers_controls_full_offload_flag():
    server = LlamaCppServer(config(), "qwen38", n_gpu_layers=42)

    assert server.args[server.args.index("-ngl") + 1] == "42"


def test_main_model_uses_its_explicit_model_root():
    server = LlamaCppServer(config(), "rooted")

    assert server.model_path == "/models-qwen38/rooted.gguf"
    assert server.args[server.args.index("-m") + 1] == "/models-qwen38/rooted.gguf"
    assert server.launch_provenance()["model_path"] == "/models-qwen38/rooted.gguf"


def test_draft_model_uses_its_own_explicit_model_root():
    server = LlamaCppServer(config(), "qwen3", draft_key="rooted", parallel=1)

    assert server.args[server.args.index("-md") + 1] == "/models-qwen38/rooted.gguf"


def test_legacy_draft_provenance_reports_automatic_parallel_value():
    server = LlamaCppServer(config(), "qwen3", draft_key="draft")

    actual_parallel = int(server.args[server.args.index("--parallel") + 1])
    assert server.launch_provenance()["options"]["parallel"] == actual_parallel


def test_launch_provenance_records_argv_paths_and_resolved_options():
    server = LlamaCppServer(
        config(), "qwen38", ctx_size=8192, parallel=1, jinja=True,
        flash_attn=True, kv_cache_type="q8_0", fit=False, no_mmproj=True,
    )

    assert server.launch_provenance() == {
        "argv": server.args,
        "model_path": "/models/qwen38.gguf",
        "binary_path": "/bin/llama-server",
        "options": {
            "ctx_size": 8192,
            "parallel": 1,
            "jinja": True,
            "flash_attn": True,
            "kv_cache_type": "q8_0",
            "fit": False,
            "no_mmproj": True,
            "extra_server_args": [],
        },
    }


def test_bash_round_trips_arguments_with_spaces_and_quotes():
    server = LlamaCppServer(
        config(), "qwen38", extra_server_args=["--metadata", "title=Qwen 3.8", "a'b"],
    )

    assert shlex.split(server._bash()) == ["exec", *server.args]


def test_tokenize_uses_pinned_server_request_contract(monkeypatch):
    seen = {}

    def fake_post(url, *, json, timeout):
        seen.update({"url": url, "json": json, "timeout": timeout})
        return httpx.Response(
            200, json={"tokens": [11, 22, 33]}, request=httpx.Request("POST", url)
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    server = LlamaCppServer(config(), "qwen38")

    assert server.tokenize("hello") == [11, 22, 33]
    assert seen == {
        "url": "http://127.0.0.1:18080/tokenize",
        "json": {"content": "hello", "add_special": False, "parse_special": True},
        "timeout": 30,
    }


def test_ngram_missing_upstream_counters_are_explicit_zero_activity():
    assert _draft_counters({}, "ngram-mod") == (0, 0)
    assert _draft_counters(
        {"draft_n": 128, "draft_n_accepted": 109}, "ngram-mod"
    ) == (128, 109)


def test_missing_draft_model_or_mtp_counters_remain_missing():
    assert _draft_counters({}, "draft-simple") == (None, None)
    assert _draft_counters({}, "draft-mtp") == (None, None)
