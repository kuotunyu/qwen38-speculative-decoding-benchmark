"""主 benchmark runner。

用法（Windows 側執行）：
    python scripts/run_bench.py --experiment configs/experiments/smoke.yaml

行為：
- 依 config 分組（同 server 設定共用一次啟動），每組先跑 warmup 再正式量測
- 每筆 run 寫一行 JSONL 到 results/raw/{experiment}.jsonl（append）
- 以 run_id 去重：中斷後重跑會跳過已完成的 run（斷點續跑）
- VRAM：server 啟動前 baseline、生成期間輪詢峰值（Windows nvidia-smi）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from engines.llamacpp import LlamaCppServer  # noqa: E402
from engines.lmstudio import LMStudioServer  # noqa: E402
from vram_monitor import VramMonitor, query_gpu_info, query_vram_mb  # noqa: E402

ENGINES = {"llamacpp": LlamaCppServer, "lmstudio": LMStudioServer}


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_prompts(tasks_cfg: dict, task: str, limit: int | None) -> list[dict]:
    pf = ROOT / tasks_cfg["tasks"][task]["prompts_file"]
    prompts = [json.loads(line) for line in pf.read_text(encoding="utf-8").splitlines() if line.strip()]
    return prompts[:limit] if limit else prompts


def run_id_of(rec: dict) -> str:
    key = "|".join(str(rec[k]) for k in
                   ("experiment", "config_id", "task", "prompt_id", "rep"))
    return hashlib.sha1(key.encode()).hexdigest()[:16]


class ServerDied(Exception):
    pass


def server_group_key(cfg: dict) -> tuple:
    # spec_n_max/n_min/p_min 必須是 server 啟動旗標（CLI），不是 request body——
    # per-request "speculative.n_max" 覆寫在目前 build 被原始碼 #if 0 停用（見 SETUP.md）。
    # 值不同就得分到不同 group、各自啟停一次 server。
    return (cfg["model"], cfg.get("spec_type", "none"), cfg.get("draft_model") or "",
            cfg.get("spec_n_max"), cfg.get("spec_n_min"), cfg.get("spec_p_min"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--out-dir", default="results/raw")
    args = ap.parse_args()

    exp = load_yaml(Path(args.experiment))
    models_cfg = load_yaml(ROOT / "configs" / "models.yaml")
    tasks_cfg = load_yaml(ROOT / "configs" / "tasks.yaml")

    engine_name = exp["engine"]
    if engine_name not in ENGINES:
        raise SystemExit(f"engine {engine_name} not implemented yet")
    ServerClass = ENGINES[engine_name]
    if engine_name == "llamacpp":
        engine_version = models_cfg["wsl"]["llama_cpp_commit"]
    else:
        ls = models_cfg["lmstudio"]
        engine_version = f"{ls['app_version']}/{ls['runtime']}"

    out_path = ROOT / args.out_dir / f"{exp['name']}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["run_id"])
            except (json.JSONDecodeError, KeyError):
                pass

    gpu_info = query_gpu_info()
    system_prompt = tasks_cfg["system_prompt"]
    seed_base = tasks_cfg["seed_base"]
    reps = exp.get("reps", 5)
    warmup_n = exp.get("warmup", 2)
    prompt_limit = exp.get("prompt_limit")

    # 依 server 設定分組，減少重啟次數
    groups: dict[tuple, list[dict]] = {}
    for cfg in exp["configs"]:
        groups.setdefault(server_group_key(cfg), []).append(cfg)

    total_written = 0
    for gkey, cfgs in groups.items():
        model_key, spec_type, draft_key, spec_n_max, spec_n_min, spec_p_min = gkey

        # 若該組所有 run 已完成則跳過啟動
        pending = False
        for cfg in cfgs:
            for task in exp["tasks"]:
                for p in load_prompts(tasks_cfg, task, prompt_limit):
                    for rep in range(reps):
                        probe = {"experiment": exp["name"], "config_id": cfg["id"],
                                 "task": task, "prompt_id": p["id"], "rep": rep}
                        if run_id_of(probe) not in done:
                            pending = True
                            break
        if not pending:
            print(f"[skip] server group {gkey} — all runs done")
            continue

        # 已知 llama.cpp 崩潰 bug（見 SETUP.md／docs/crash-nmax8-backtrace.log）：
        # server 啟動健康後，warmup 第一個請求仍可能觸發 GGML_ASSERT 讓 process
        # 直接消失。這裡失敗重試最多 3 次（每次重啟全新 server），仍失敗就跳過
        # 這組（不寫入任何資料，group 標記為 skipped），絕不讓整支腳本崩潰、
        # 拖累後面已排好的其他組。
        max_attempts = 3
        server = None
        warmup_ok = False
        vram_before = query_vram_mb()
        for attempt in range(1, max_attempts + 1):
            print(f"[server] starting (attempt {attempt}/{max_attempts}): "
                  f"model={model_key} spec={spec_type} draft={draft_key or '-'} "
                  f"n_max={spec_n_max} n_min={spec_n_min} p_min={spec_p_min}")
            server = ServerClass(models_cfg, model_key,
                                 spec_type=spec_type, draft_key=draft_key or None,
                                 spec_n_max=spec_n_max, spec_n_min=spec_n_min,
                                 spec_p_min=spec_p_min)
            try:
                server.start()
                vram_loaded = query_vram_mb()
                for i in range(warmup_n):
                    server.chat(system_prompt, "Say OK.", max_tokens=16,
                                sampling={"temperature": 0.0}, seed=seed_base)
                warmup_ok = True
                break
            except Exception as e:  # noqa: BLE001
                print(f"[server] warmup failed (attempt {attempt}/{max_attempts}): "
                      f"{type(e).__name__}: {e}")
                server.stop()
                time.sleep(3)
        if not warmup_ok:
            print(f"[server] GROUP_SKIPPED after {max_attempts} failed attempts: "
                  f"model={model_key} spec={spec_type} draft={draft_key or '-'} "
                  f"n_max={spec_n_max} — no data written for this group")
            continue

        try:
            server.props()
        except Exception:
            pass

        try:
            for cfg in cfgs:
                sampling = dict(tasks_cfg["sampling"][cfg["sampling"]])
                overrides = cfg.get("request_overrides") or {}
                for task in exp["tasks"]:
                    max_tokens = tasks_cfg["tasks"][task]["max_tokens"]
                    for p in load_prompts(tasks_cfg, task, prompt_limit):
                        for rep in range(reps):
                            rec = {
                                "experiment": exp["name"],
                                "config_id": cfg["id"],
                                "task": task,
                                "prompt_id": p["id"],
                                "rep": rep,
                            }
                            rid = run_id_of(rec)
                            if rid in done:
                                continue
                            mon = VramMonitor(interval=1.0)
                            mon.start()
                            status, error, result = "ok", None, {}
                            try:
                                result = server.chat(
                                    system_prompt, p["user"],
                                    max_tokens=max_tokens,
                                    sampling=sampling,
                                    seed=seed_base + rep,
                                    request_overrides=overrides,
                                )
                            except Exception as e:  # noqa: BLE001
                                status, error = "error", f"{type(e).__name__}: {e}"
                            vram_peak = mon.stop()

                            server_died = status == "error" and not server.is_alive()

                            content = result.pop("content", "")
                            rec.update({
                                "run_id": rid,
                                "ts": datetime.now(timezone.utc).isoformat(),
                                "engine": engine_name,
                                "engine_version": engine_version,
                                "model": model_key,
                                "draft_model": draft_key or None,
                                "spec_type": spec_type,
                                "spec_n_max": spec_n_max,
                                "spec_n_min": spec_n_min,
                                "spec_p_min": spec_p_min,
                                "sampling": sampling,
                                "seed": seed_base + rep,
                                "max_tokens": max_tokens,
                                "request_overrides": overrides,
                                "status": status,
                                "error": error,
                                **result,
                                "content_sha256": hashlib.sha256(
                                    content.encode()).hexdigest(),
                                "content": content,
                                "vram_before_mb": vram_before,
                                "vram_loaded_mb": vram_loaded,
                                "vram_peak_mb": vram_peak,
                                **gpu_info,
                            })
                            with open(out_path, "a", encoding="utf-8") as f:
                                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            done.add(rid)
                            total_written += 1
                            tps = result.get("predicted_per_second")
                            acc = result.get("acceptance_rate")
                            print(f"  [{cfg['id']}] {task}/{p['id']} rep{rep}: "
                                  f"tok/s={tps and round(tps, 1)} "
                                  f"acc={acc and round(acc, 3)} {status}")
                            if server_died:
                                # server process 真的死了（已知崩潰 bug 有時在
                                # warmup 之後才發作）——這筆已照常記錄，不再對
                                # 死掉的 server 送剩下必失敗的請求，跳到下一組。
                                raise ServerDied(
                                    f"server died mid-group at {cfg['id']}/{task}/{p['id']}")
        except ServerDied as e:
            print(f"[server] {e} — GROUP_ABORTED, moving to next group")
        finally:
            server.stop()
            time.sleep(2)

    print(f"done. wrote {total_written} new runs -> {out_path}")


if __name__ == "__main__":
    main()
