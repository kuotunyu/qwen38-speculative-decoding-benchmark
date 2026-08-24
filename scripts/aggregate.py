"""聚合 Phase 2 全部原始結果，輸出分析用 CSV。

用法：
    python scripts/aggregate.py

輸入：results/raw/{tier_a_core,tier_a_core_lmstudio,tier_b_draftlen,
      tier_c_quant,tier_d_large,tier_e_ngram,tier_f_llama}.jsonl
輸出：
    results/aggregated/by_config_task.csv   每 (engine,tier,config,task) 一列：中位數/IQR
    results/aggregated/by_prompt_pair.csv   配對加速倍率（同 prompt 的 draft on/off 比值），逐 prompt
    results/aggregated/summary_matrix.csv   Tier A 任務×設定加速矩陣（EVAL_REPORT 置頂表格用）
    results/aggregated/losslessness.csv     temp=0 exact-match 比例（按 tier/config 分組）
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "aggregated"
OUT.mkdir(parents=True, exist_ok=True)

TIER_FILES = {
    "tier_a_core": "A",
    "tier_a_core_lmstudio": "A",
    "tier_b_draftlen": "B",
    "tier_c_quant": "C",
    "tier_d_large": "D",
    "tier_e_ngram": "E",
    "tier_f_llama": "F",
}


def load_all() -> pd.DataFrame:
    rows = []
    for fname in TIER_FILES:
        path = RAW / f"{fname}.jsonl"
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                r["source_file"] = fname
                r["tier"] = TIER_FILES[fname]
                rows.append(r)
    df = pd.DataFrame(rows)
    # sampling 是 dict，拆出 temperature 方便分組
    df["temperature"] = df["sampling"].apply(lambda s: s.get("temperature") if isinstance(s, dict) else None)
    return df


def iqr(s: pd.Series) -> float:
    s = s.dropna()
    if len(s) < 2:
        return 0.0
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    return float(q3 - q1)


def by_config_task(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df["status"] == "ok"]
    g = ok.groupby(["engine", "tier", "source_file", "config_id", "model", "spec_type",
                     "draft_model", "spec_n_max", "temperature", "task"], dropna=False)
    agg = g.agg(
        n=("run_id", "count"),
        tok_s_median=("predicted_per_second", "median"),
        tok_s_iqr=("predicted_per_second", iqr),
        acceptance_median=("acceptance_rate", "median"),
        draft_n_sum=("draft_n", "sum"),
        draft_n_accepted_sum=("draft_n_accepted", "sum"),
        predicted_n_median=("predicted_n", "median"),
        vram_peak_max=("vram_peak_mb", "max"),
    ).reset_index()
    # 用總 accepted/總 draft_n 算「pooled 接受率」（比逐筆中位數再取中位數更穩定）
    agg["acceptance_pooled"] = agg["draft_n_accepted_sum"] / agg["draft_n_sum"]
    return agg


def paired_speedup(df: pd.DataFrame, tier_filter: str, base_cfg: str, draft_cfg: str,
                    engine: str | None = None) -> pd.DataFrame:
    """同一 prompt 的 draft on/off 各自取 reps 中位數 tok/s，算配對加速倍率。"""
    sub = df[(df["tier"] == tier_filter) & (df["status"] == "ok")]
    if engine:
        sub = sub[sub["engine"] == engine]
    base = sub[sub["config_id"] == base_cfg].groupby(["task", "prompt_id"])["predicted_per_second"].median()
    draft = sub[sub["config_id"] == draft_cfg].groupby(["task", "prompt_id"])["predicted_per_second"].median()
    acc = sub[sub["config_id"] == draft_cfg].groupby(["task", "prompt_id"])["acceptance_rate"].median()
    out = pd.DataFrame({"base_tok_s": base, "draft_tok_s": draft, "acceptance_rate": acc}).dropna()
    out["speedup"] = out["draft_tok_s"] / out["base_tok_s"]
    out = out.reset_index()
    out["tier"] = tier_filter
    out["base_cfg"] = base_cfg
    out["draft_cfg"] = draft_cfg
    return out


def summary_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Tier A 任務 x 設定加速矩陣（兩引擎、兩 temperature）。"""
    rows = []
    for engine, base_cfg, draft_cfg, temp_label in [
        ("llamacpp", "base-t0", "draft-t0", "t0"),
        ("llamacpp", "base-t08", "draft-t08", "t08"),
        ("lmstudio", "base-t0", "draft-t0", "t0"),
        ("lmstudio", "base-t08", "draft-t08", "t08"),
    ]:
        paired = paired_speedup(df, "A", base_cfg, draft_cfg, engine=engine)
        for task, grp in paired.groupby("task"):
            rows.append({
                "engine": engine, "temperature": temp_label, "task": task,
                "n_prompts": len(grp),
                "speedup_median": grp["speedup"].median(),
                "acceptance_median": grp["acceptance_rate"].median(),
            })
    return pd.DataFrame(rows)


def losslessness(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """temp=0 exact-match 拆成兩個獨立問題（見 PLAN.md／Phase 1 發現）：

    1. rep_determinism：同一個 config 重複呼叫 3-5 次，是否逐位元相同——
       這是「這台 GPU/build 在 temp=0 下本來就有多少雜訊」的基準線，
       跟有沒有開 draft 無關（batched decode 的浮點數 reduction 順序
       非結合性，某些 prompt 在特定位置 top-1/top-2 logit 極接近時
       會因批次形狀不同而翻轉 argmax）。
    2. cross_config_match：拿掉 rep 雜訊後（用每個 config 出現次數最多
       的 hash 當代表值），不同 config（如 base vs draft）之間是否一致——
       這才是「投機解碼有沒有多引入分岔」的真正問題。
    """
    ok0 = df[(df["status"] == "ok") & (df["temperature"] == 0.0)]

    rep_rows = []
    for (tier, engine, config_id, task, prompt_id), grp in ok0.groupby(
            ["tier", "engine", "config_id", "task", "prompt_id"]):
        hashes = grp["content_sha256"]
        rep_rows.append({
            "tier": tier, "engine": engine, "config_id": config_id,
            "task": task, "prompt_id": prompt_id,
            "n_reps": len(hashes), "n_unique": hashes.nunique(),
            "rep_consistent": hashes.nunique() == 1,
        })
    rep_df = pd.DataFrame(rep_rows)

    cross_rows = []
    for (tier, engine, task, prompt_id), grp in ok0.groupby(
            ["tier", "engine", "task", "prompt_id"]):
        # 每個 config 的代表值 = 該 config 內出現次數最多的 hash（眾數）
        rep_hash = grp.groupby("config_id")["content_sha256"].agg(
            lambda s: s.mode().iloc[0])
        cross_rows.append({
            "tier": tier, "engine": engine, "task": task, "prompt_id": prompt_id,
            "n_configs": len(rep_hash),
            "cross_config_match": rep_hash.nunique() == 1,
        })
    cross_df = pd.DataFrame(cross_rows)
    return rep_df, cross_df


def main() -> None:
    print("loading all raw results...")
    df = load_all()
    print(f"total rows: {len(df)}")

    bct = by_config_task(df)
    bct.to_csv(OUT / "by_config_task.csv", index=False, encoding="utf-8-sig")
    print(f"-> by_config_task.csv ({len(bct)} rows)")

    mat = summary_matrix(df)
    mat.to_csv(OUT / "summary_matrix.csv", index=False, encoding="utf-8-sig")
    print(f"-> summary_matrix.csv ({len(mat)} rows)")

    # Tier B 沒有自己的 base 組（沒開 draft 的對照），加速倍率改在 EVAL_REPORT
    # 階段用 Tier A 的 base-t0/t08（同 model/context 設定）當分母換算
    tb = bct[bct["tier"] == "B"][["config_id", "task", "temperature", "tok_s_median",
                                    "acceptance_pooled", "n"]]
    tb.to_csv(OUT / "tier_b_by_task.csv", index=False, encoding="utf-8-sig")
    print(f"-> tier_b_by_task.csv ({len(tb)} rows)")

    rep_df, cross_df = losslessness(df)
    rep_df.to_csv(OUT / "losslessness_rep_determinism.csv", index=False, encoding="utf-8-sig")
    cross_df.to_csv(OUT / "losslessness_cross_config.csv", index=False, encoding="utf-8-sig")
    rep_rate = rep_df["rep_consistent"].mean() if len(rep_df) else float("nan")
    cross_rate = cross_df["cross_config_match"].mean() if len(cross_df) else float("nan")
    print(f"-> losslessness_rep_determinism.csv ({len(rep_df)} rows), "
          f"rep 內部一致比例 = {rep_rate:.1%}（GPU/build 雜訊基準線）")
    print(f"-> losslessness_cross_config.csv ({len(cross_df)} rows), "
          f"跨 config 一致比例 = {cross_rate:.1%}（拿掉 rep 雜訊後，投機解碼是否多引入分岔）")
    print("按 tier 拆開：")
    print(rep_df.groupby(["tier", "engine"])["rep_consistent"].agg(["count", "mean"]))
    print(cross_df.groupby(["tier", "engine"])["cross_config_match"].agg(["count", "mean"]))

    print("done.")


if __name__ == "__main__":
    main()
