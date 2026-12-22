"""llama.cpp 引擎：經 wsl.exe 管理 llama-server 生命週期 + streaming 請求。

- server 在 WSL 內跑（CUDA），Windows 端經 localhostForwarding 以 127.0.0.1 連入
- 統計來源：response 尾端的 timings 物件（predicted_per_second / draft_n / draft_n_accepted）
- TTFT 由 client 端 streaming 首個內容 chunk 計時（LM Studio 只有 server 回報值，不可跨引擎比較）
"""
from __future__ import annotations

import json
import shlex
import subprocess
import threading
import time
import uuid
from collections import deque

import httpx


def _draft_counters(timings: dict, spec_type: str) -> tuple[int | None, int | None]:
    """Normalize only b10588 ngram's documented zero-proposal omission."""
    if (
        spec_type == "ngram-mod"
        and "draft_n" not in timings
        and "draft_n_accepted" not in timings
    ):
        return 0, 0
    return timings.get("draft_n"), timings.get("draft_n_accepted")


class LlamaCppServer:
    STDERR_TAIL_LINES = 200
    STDERR_LINE_CHARS = 4096

    def __init__(self, models_cfg: dict, model_key: str,
                 spec_type: str = "none", draft_key: str | None = None,
                 spec_n_max: int | None = None, spec_n_min: int | None = None,
                 spec_p_min: float | None = None, *,
                 ctx_size: int | None = None, parallel: int | None = None,
                 jinja: bool | None = None, flash_attn: bool | None = None,
                 kv_cache_type: str | None = None, fit: bool | None = None,
                 no_mmproj: bool | None = None, n_gpu_layers: int | None = None,
                 extra_server_args: list[str] | None = None):
        wsl = models_cfg["wsl"]
        srv = models_cfg["server"]
        self.distro = wsl["distro"]
        self.bin = wsl["llama_server_bin"]
        self.models_dir = wsl["models_dir"]
        self.host = srv["host"]
        self.port = srv["port"]
        self.base_url = f"http://{self.host}:{self.port}"
        self.model_key = model_key
        self.spec_type = spec_type
        self.draft_key = draft_key
        self.ctx_size = ctx_size if ctx_size is not None else srv["ctx_size"]
        self.parallel = parallel
        self.jinja = jinja
        self.flash_attn = flash_attn
        self.kv_cache_type = kv_cache_type
        self.fit = fit
        self.no_mmproj = no_mmproj
        self.n_gpu_layers = (
            n_gpu_layers if n_gpu_layers is not None else srv["n_gpu_layers"]
        )
        self.extra_server_args = list(extra_server_args or [])

        model = models_cfg["models"][model_key]
        self.model_root = model.get("models_dir", self.models_dir)
        self.model_path = f"{self.model_root}/{model['file']}"
        family = model["family"]
        self.family_args = list(
            models_cfg.get("family_args", {}).get(family, {}).get("extra_server_args", []))

        args = [
            self.bin,
            "-m", self.model_path,
            "--host", "127.0.0.1", "--port", str(self.port),
            "-ngl", str(self.n_gpu_layers),
            "-c", str(self.ctx_size),
            "--no-webui",
        ]
        if spec_type != "none":
            args += ["--spec-type", spec_type]
        if draft_key:
            draft = models_cfg["models"][draft_key]
            draft_root = draft.get("models_dir", self.models_dir)
            args += ["-md", f"{draft_root}/{draft['file']}",
                     "--spec-draft-ngl", "999"]
        # 注意：per-request "speculative.n_max" 等 body 覆寫在 e3546c7 build 中
        # 被原始碼 `#if 0` 整段停用（tools/server/server-schema.cpp:197），
        # 掃描 draft 長度只能靠這裡的 CLI 旗標 + 重啟 server（已在 Phase 1 smoke 驗證）。
        if spec_n_max is not None:
            args += ["--spec-draft-n-max", str(spec_n_max)]
        if spec_n_min is not None:
            args += ["--spec-draft-n-min", str(spec_n_min)]
        if spec_p_min is not None:
            args += ["--spec-draft-p-min", str(spec_p_min)]
        if parallel is not None:
            args += ["--parallel", str(parallel)]
        elif draft_key:
            # 已確認的 e3546c7 崩潰 bug：draft context 的 n_outputs_max 在
            # common/speculative.cpp:2224 (common_base_params_to_speculative)
            # 被寫死等於 --parallel（預設 4），完全沒跟著 --spec-draft-n-max 放大，
            # 觸發 GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max) 導致 server
            # 直接當掉。原本以為邊界在 n_max>=8（手動測試 n_max=6/7 穩定、8 必崩），
            # 但正式跑 Tier B 時 n_max=4（預設 parallel=4，未套用 workaround）也在
            # warmup 崩潰——證明邊界不是乾淨的靜態門檻，疑似跟實際 batch/token
            # 內容動態相關、具間歇性。**修正**：不再只在 n_max>=8 才加保護，
            # 任何有 draft 模型的組態一律加寬鬆的 --parallel 安全邊界（VRAM 增量
            # <1GB，因 kv_unified=true 不會依 slot 數倍增；concurrency 仍固定 1，
            # 不影響量測）。未完全查清確切邊界公式，列為已知限制（見
            # PLAN.md／SETUP.md／docs/crash-nmax8-backtrace.log）。
            effective_n_max = spec_n_max if spec_n_max is not None else 3  # CLI 預設值
            self.parallel = max(effective_n_max, 4) + 8
            args += ["--parallel", str(self.parallel)]
        if jinja is not None:
            args += ["--jinja" if jinja else "--no-jinja"]
        if flash_attn is not None:
            args += ["--flash-attn", "on" if flash_attn else "off"]
        if kv_cache_type is not None:
            args += ["--cache-type-k", kv_cache_type,
                     "--cache-type-v", kv_cache_type]
        if fit is not None:
            args += ["--fit", "on" if fit else "off"]
        if no_mmproj is not None:
            args += ["--no-mmproj" if no_mmproj else "--mmproj-auto"]
        self.spec_n_max = spec_n_max
        self.spec_n_min = spec_n_min
        self.spec_p_min = spec_p_min
        args += self.family_args
        args += self.extra_server_args
        self.args = args
        self.proc: subprocess.Popen | None = None
        self._stderr_lines: deque[str] = deque(maxlen=self.STDERR_TAIL_LINES)
        self._stderr_thread: threading.Thread | None = None
        self._linux_pid: int | None = None
        self._pidfile = f"/tmp/specdec-llama-{uuid.uuid4().hex}.pid"

    def _bash(self) -> str:
        quoted = " ".join(shlex.quote(a) for a in self.args)
        return f"exec {quoted}"

    def launch_provenance(self) -> dict:
        return {
            "argv": list(self.args),
            "model_path": self.model_path,
            "binary_path": self.bin,
            "options": {
                "ctx_size": self.ctx_size,
                "parallel": self.parallel,
                "jinja": self.jinja,
                "flash_attn": self.flash_attn,
                "kv_cache_type": self.kv_cache_type,
                "fit": self.fit,
                "no_mmproj": self.no_mmproj,
                "extra_server_args": list(self.extra_server_args),
            },
        }

    def start(self, timeout: float = 600.0):
        launch = (
            f"umask 077; printf '%s\\n' \"$$\" > {shlex.quote(self._pidfile)}; "
            f"{self._bash()}"
        )
        cmd = ["wsl.exe", "-d", self.distro, "-e", "bash", "-lc", launch]
        self.proc = subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        if self.proc.stderr is None:
            raise RuntimeError("llama-server stderr pipe was not created")
        self._start_stderr_drain(self.proc.stderr)
        self._linux_pid = self._await_linux_pid()
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited early (rc={self.proc.returncode})")
            try:
                r = httpx.get(f"{self.base_url}/health", timeout=2)
                if r.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(1)
        raise TimeoutError("llama-server did not become healthy in time")

    def _await_linux_pid(self, timeout: float = 10.0) -> int:
        deadline = time.time() + timeout
        while time.time() < deadline:
            pid = self._read_published_linux_pid()
            if pid is not None:
                return pid
            if self.proc is not None and self.proc.poll() is not None:
                break
            time.sleep(0.1)
        raise RuntimeError("llama-server Linux PID was not published")

    def _read_published_linux_pid(self) -> int | None:
        command = 'test -s "$1" && cat -- "$1"'
        result = subprocess.run(
            ["wsl.exe", "-d", self.distro, "-e", "bash", "-lc",
             command, "--", self._pidfile],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode != 0:
            return None
        try:
            pid = int(result.stdout.strip())
        except ValueError:
            return None
        return pid if pid > 1 else None

    def _start_stderr_drain(self, stream):
        self._stderr_lines.clear()

        def drain():
            for line in stream:
                self._stderr_lines.append(line.rstrip("\r\n")[-self.STDERR_LINE_CHARS:])

        self._stderr_thread = threading.Thread(target=drain, daemon=True)
        self._stderr_thread.start()

    def stderr_tail(self) -> str | None:
        if not self._stderr_lines:
            return None
        return "\n".join(self._stderr_lines)

    def stop(self):
        process = self.proc
        if process and process.poll() is None:
            linux_pid = self._linux_pid
            if linux_pid is None:
                try:
                    linux_pid = self._read_published_linux_pid()
                except (OSError, subprocess.SubprocessError):
                    linux_pid = None
            if linux_pid is not None:
                self._terminate_linux_process(linux_pid)
            else:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=5)
        if process is not None and process.stderr is not None and not process.stderr.closed:
            process.stderr.close()
        self.proc = None
        self._stderr_thread = None
        self._linux_pid = None

    def _terminate_linux_process(self, pid: int) -> None:
        command = r'''set -euo pipefail
pid="$1"
expected="$2"
pidfile="$3"
if [ -e "/proc/$pid/exe" ]; then
    actual="$(readlink -f -- "/proc/$pid/exe")"
    wanted="$(readlink -f -- "$expected")"
    if [ "$actual" != "$wanted" ]; then
        printf '%s\n' "refusing to terminate PID $pid: executable is $actual" >&2
        exit 42
    fi
    kill -TERM -- "$pid"
    for _ in $(seq 1 100); do
        [ ! -e "/proc/$pid/exe" ] && break
        sleep 0.1
    done
    if [ -e "/proc/$pid/exe" ]; then
        kill -KILL -- "$pid"
    fi
fi
rm -f -- "$pidfile"
'''
        result = subprocess.run(
            ["wsl.exe", "-d", self.distro, "-e", "bash", "-lc", command,
             "--", str(pid), self.bin, self._pidfile],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip()
            raise RuntimeError(
                f"failed to terminate launched llama-server PID {pid}: {detail}"
            )

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def is_healthy(self) -> bool:
        if not self.is_alive():
            return False
        try:
            return httpx.get(f"{self.base_url}/health", timeout=2).status_code == 200
        except httpx.HTTPError:
            return False

    def props(self) -> dict:
        return httpx.get(f"{self.base_url}/props", timeout=10).json()

    def tokenize(self, text: str) -> list[int]:
        response = httpx.post(
            f"{self.base_url}/tokenize",
            json={"content": text, "add_special": False, "parse_special": True},
            timeout=30,
        )
        response.raise_for_status()
        return response.json()["tokens"]

    def chat(self, system: str, user: str, *, max_tokens: int,
             sampling: dict, seed: int,
             request_overrides: dict | None = None) -> dict:
        """streaming 請求；回傳量測結果 dict。"""
        body: dict = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": True,
            "max_tokens": max_tokens,
            "seed": seed,
            "cache_prompt": False,   # 防 prompt cache 虛增速度
            "timings_per_token": True,
        }
        body.update(sampling)
        if request_overrides:
            body.update(request_overrides)

        content_parts: list[str] = []
        ttft_ms = None
        timings: dict = {}
        t0 = time.perf_counter()
        with httpx.Client(timeout=httpx.Timeout(600, connect=10)) as client:
            with client.stream(
                    "POST", f"{self.base_url}/v1/chat/completions",
                    json=body) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = line[len("data: "):]
                    if payload.strip() == "[DONE]":
                        break
                    chunk = json.loads(payload)
                    if "timings" in chunk:
                        timings = chunk["timings"]
                    for choice in chunk.get("choices", []):
                        delta = choice.get("delta", {})
                        piece = delta.get("content")
                        if piece:
                            if ttft_ms is None:
                                ttft_ms = (time.perf_counter() - t0) * 1000
                            content_parts.append(piece)
        total_ms = (time.perf_counter() - t0) * 1000

        draft_n, draft_acc = _draft_counters(timings, self.spec_type)
        return {
            "content": "".join(content_parts),
            "ttft_client_ms": ttft_ms,
            "total_client_ms": total_ms,
            "prompt_n": timings.get("prompt_n"),
            "prompt_ms": timings.get("prompt_ms"),
            "predicted_n": timings.get("predicted_n"),
            "predicted_ms": timings.get("predicted_ms"),
            "predicted_per_second": timings.get("predicted_per_second"),
            "draft_n": draft_n,
            "draft_n_accepted": draft_acc,
            "acceptance_rate": (draft_acc / draft_n) if draft_n else None,
        }
