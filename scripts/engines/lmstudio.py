"""LM Studio 引擎：用 `lms` CLI 管理模型載入/卸載 + REST API 請求。

- LM Studio app 常駐（Windows 原生 GUI），Local Server 需在 app 內手動開啟一次
  （Developer > Local Server > Status 開關），之後由 runner 全自動控制模型載入
- 統計來源：非 streaming `/api/v0/chat/completions` 一次回應同時含
  `usage.total_draft_tokens_count` 等 draft 統計與 `stats.tokens_per_second`
  （v1 端點完全沒有這些欄位，且 streaming 模式的 draft 統計只出現在最後一個
  SSE chunk、且不含 tokens_per_second——實測後改用非 streaming 較簡單可靠）
- Qwen3 關閉 thinking：實測 `chat_template_kwargs` 對 LM Studio 無效，
  改用模型原生支援的 `/no_think` 附加在 system prompt 尾端（已驗證生效）
- draft 開關與長度：`lms load` 的 CLI 旗標控制（--speculative-draft-simple /
  --speculative-draft-max-tokens 等），每次切換都要 unload + reload
"""
from __future__ import annotations

import subprocess
import time

import httpx


class LMStudioServer:
    def __init__(self, models_cfg: dict, model_key: str,
                 spec_type: str = "none", draft_key: str | None = None,
                 spec_n_max: int | None = None, spec_n_min: int | None = None,
                 spec_p_min: float | None = None):
        ls = models_cfg["lmstudio"]
        self.lms_bin = ls["lms_bin"]
        self.base_url = ls["base_url"]
        self.api_path = ls["api_path"]
        self.model_key = model_key
        self.draft_key = draft_key
        self.spec_type = spec_type
        self.spec_n_max = spec_n_max
        self.spec_n_min = spec_n_min
        self.spec_p_min = spec_p_min

        model = models_cfg["models"][model_key]
        self.family = model["family"]
        self.no_think_suffix = ls.get("family_no_think_suffix", {}).get(self.family, "")

        self.identifier = ls["model_keys"][model_key]
        ctx = models_cfg["server"]["ctx_size"]
        parallel = ls.get("parallel", 4)

        load_args = [self.lms_bin, "load", self.identifier,
                     "--context-length", str(ctx),
                     "--parallel", str(parallel),
                     "--identifier", self.identifier, "-y"]
        if draft_key and spec_type != "none":
            draft_id = ls["model_keys"][draft_key]
            load_args += ["--speculative-draft-simple",
                          "--speculative-draft-model", draft_id]
            if spec_n_max is not None:
                load_args += ["--speculative-draft-max-tokens", str(spec_n_max)]
            if spec_n_min is not None:
                load_args += ["--speculative-draft-min-tokens", str(spec_n_min)]
            if spec_p_min is not None:
                load_args += ["--speculative-draft-min-continue-probability",
                              str(spec_p_min)]
        self.load_args = load_args

    def start(self, timeout: float = 180.0) -> None:
        subprocess.run([self.lms_bin, "unload", "-a"],
                        capture_output=True, text=True,
                        encoding="utf-8", errors="replace", timeout=60)
        r = subprocess.run(self.load_args, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError(f"lms load failed (rc={r.returncode}): "
                                f"{r.stdout}\n{r.stderr}")

    def stop(self) -> None:
        subprocess.run([self.lms_bin, "unload", "-a"],
                        capture_output=True, text=True,
                        encoding="utf-8", errors="replace", timeout=60)

    def is_alive(self) -> bool:
        # LM Studio app 本身常駐，個別請求失敗多半是暫時性問題（timeout、模型
        # 還在載入等），沒有等同 llama.cpp subprocess.poll() 的低成本存活檢查，
        # 故一律視為存活——單筆失敗記錄下來即可，不觸發整組中止邏輯。
        return True

    def props(self) -> dict:
        try:
            r = httpx.get(f"{self.base_url}/api/v0/models", timeout=10)
            return r.json()
        except Exception:
            return {}

    def chat(self, system: str, user: str, *, max_tokens: int,
             sampling: dict, seed: int,
             request_overrides: dict | None = None) -> dict:
        system_eff = system + self.no_think_suffix
        body: dict = {
            "model": self.identifier,
            "messages": [
                {"role": "system", "content": system_eff},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "stream": False,
            "seed": seed,
        }
        body.update(sampling)
        if request_overrides:
            body.update(request_overrides)

        t0 = time.perf_counter()
        resp = httpx.post(f"{self.base_url}{self.api_path}", json=body,
                          timeout=httpx.Timeout(600, connect=10))
        resp.raise_for_status()
        total_ms = (time.perf_counter() - t0) * 1000
        data = resp.json()

        usage = data.get("usage", {})
        stats = data.get("stats", {})
        content = data["choices"][0]["message"].get("content", "")

        draft_n = usage.get("total_draft_tokens_count")
        draft_acc = usage.get("accepted_draft_tokens_count")
        gen_time = stats.get("generation_time")

        return {
            "content": content,
            "ttft_client_ms": None,  # 非 streaming 無法量 client 端 TTFT
            "ttft_server_s": stats.get("time_to_first_token"),
            "total_client_ms": total_ms,
            "prompt_n": usage.get("prompt_tokens"),
            "prompt_ms": None,
            "predicted_n": usage.get("completion_tokens"),
            "predicted_ms": gen_time * 1000 if gen_time is not None else None,
            "predicted_per_second": stats.get("tokens_per_second"),
            "draft_n": draft_n,
            "draft_n_accepted": draft_acc,
            "acceptance_rate": (draft_acc / draft_n) if draft_n else None,
            "reasoning_tokens": usage.get("completion_tokens_details", {})
                                     .get("reasoning_tokens"),
            "draft_model_reported": data.get("draft_model"),
            "runtime_reported": data.get("runtime", {}).get("version")
                                 if isinstance(data.get("runtime"), dict) else None,
        }
