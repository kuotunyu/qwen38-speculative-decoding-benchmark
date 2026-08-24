"""Phase 3 圖表：讀 results/aggregated/*.csv，輸出 PNG 到 figures/。

配色原則（見 dataviz skill）：
- 任務類別用固定順序的 Okabe-Ito 色盲安全色票，非循環預設色
- 加速倍率天生是「以 1.0x 為中性點」的發散量，統一用發散色階（RdBu，
  1.0x=白、>1x 藍、<1x 紅），不用彩虹色階
- 不用雙軸；需要兩個量綱時拆成並排子圖
- 圖例固定存在（≥2 series），數值用文字/直接標籤而非塞滿每個點
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parent.parent
AGG = ROOT / "results" / "aggregated"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Okabe-Ito 色盲安全色票，固定指派給 4 個任務（順序不因篩選而改變）
TASK_ORDER = ["code", "translation_en_zh", "creative_zh", "json_extract"]
TASK_LABEL = {"code": "程式碼補全", "translation_en_zh": "英翻中",
              "creative_zh": "繁中創意寫作", "json_extract": "JSON 抽取"}
TASK_COLOR = {
    "code": "#0072B2",              # 藍
    "translation_en_zh": "#E69F00",  # 橘
    "creative_zh": "#D55E00",        # 朱紅
    "json_extract": "#009E73",       # 綠
}
ENGINE_LABEL = {"llamacpp": "llama.cpp", "lmstudio": "LM Studio"}
ENGINE_MARKER = {"llamacpp": "o", "lmstudio": "^"}

plt.rcParams.update({
    "font.sans-serif": ["Microsoft JhengHei", "Noto Sans CJK TC", "Arial"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
})


def fig1_speedup_heatmap():
    """任務 × (引擎,temperature) 加速倍率矩陣。發散色階，1.0x=中性。"""
    df = pd.read_csv(AGG / "summary_matrix.csv")
    cols = [(e, t) for e in ["llamacpp", "lmstudio"] for t in ["t0", "t08"]]
    col_labels = [f"{ENGINE_LABEL[e]}\ntemp={'0' if t=='t0' else '0.8'}" for e, t in cols]
    mat = np.full((len(TASK_ORDER), len(cols)), np.nan)
    for i, task in enumerate(TASK_ORDER):
        for j, (e, t) in enumerate(cols):
            row = df[(df["task"] == task) & (df["engine"] == e) & (df["temperature"] == t)]
            if len(row):
                mat[i, j] = row["speedup_median"].iloc[0]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    norm = TwoSlopeNorm(vmin=min(0.5, np.nanmin(mat)), vcenter=1.0,
                        vmax=max(1.6, np.nanmax(mat)))
    im = ax.imshow(mat, cmap="RdBu", norm=norm, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(col_labels, fontsize=9)
    ax.set_yticks(range(len(TASK_ORDER)))
    ax.set_yticklabels([TASK_LABEL[t] for t in TASK_ORDER], fontsize=10)
    for i in range(len(TASK_ORDER)):
        for j in range(len(cols)):
            v = mat[i, j]
            if not np.isnan(v):
                color = "white" if abs(v - 1.0) > 0.35 else "black"
                ax.text(j, i, f"{v:.2f}x", ha="center", va="center",
                        fontsize=11, color=color, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("加速倍率（1.0x = 與 baseline 打平）", fontsize=9)
    ax.set_title("任務 × 引擎 × Temperature 加速矩陣（Tier A，中位數）", fontsize=12, pad=10)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(FIG / "01_speedup_matrix.png")
    plt.close(fig)


def fig2_acceptance_vs_speedup():
    """接受率 vs 加速倍率散點，按任務著色、按引擎用不同 marker。"""
    df = pd.read_csv(AGG / "summary_matrix.csv").copy()
    df = df[df["temperature"] == "t0"]  # temp0 為主，避免過度擁擠
    df["acceptance_pct"] = df["acceptance_median"] * 100  # CSV 裡是 0-1 小數

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for _, row in df.iterrows():
        ax.scatter(row["acceptance_pct"], row["speedup_median"],
                   c=TASK_COLOR[row["task"]], marker=ENGINE_MARKER[row["engine"]],
                   s=140, edgecolor="white", linewidth=0.8, zorder=3)

    ax.axhline(1.0, color="#555555", linewidth=1.2, linestyle="--", zorder=1)
    ax.text(ax.get_xlim()[1], 1.02, "打平線（1.0x）", fontsize=8, color="#555555",
            ha="right")

    # 標出「高接受率仍變慢」區：接受率>60% 但 speedup<1
    danger = df[(df["acceptance_pct"] > 60) & (df["speedup_median"] < 1.0)]
    for _, row in danger.iterrows():
        ax.annotate(f"{TASK_LABEL[row['task']]}\n({ENGINE_LABEL[row['engine']]})",
                    (row["acceptance_pct"], row["speedup_median"]),
                    xytext=(8, -14), textcoords="offset points", fontsize=8,
                    color="#B00020", fontweight="bold")

    ax.set_xlabel("接受率（%）", fontsize=10)
    ax.set_ylabel("加速倍率", fontsize=10)
    ax.set_title("接受率 vs 加速倍率（temp=0；紅字＝接受率高但仍變慢）", fontsize=12, pad=10)

    task_handles = [plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=c,
                               markersize=10, label=TASK_LABEL[t])
                    for t, c in TASK_COLOR.items()]
    engine_handles = [plt.Line2D([0], [0], marker=m, color="#444444", linestyle="",
                                 markersize=9, label=ENGINE_LABEL[e])
                      for e, m in ENGINE_MARKER.items()]
    leg1 = ax.legend(handles=task_handles, title="任務", loc="upper left",
                     fontsize=8, title_fontsize=9)
    ax.add_artist(leg1)
    ax.legend(handles=engine_handles, title="引擎（marker）", loc="lower right",
             fontsize=8, title_fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "02_acceptance_vs_speedup.png")
    plt.close(fig)


def fig3_draft_length_scan():
    """Tier B：draft 長度（n_max）對 tok/s 與接受率的影響，並排子圖（避免雙軸）。"""
    df = pd.read_csv(AGG / "tier_b_by_task.csv")
    df = df[df["temperature"] == 0.0]
    df["n_max"] = df["config_id"].str.extract(r"nmax(\d+)").astype(int)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for task in TASK_ORDER:
        sub = df[df["task"] == task].sort_values("n_max")
        axes[0].plot(sub["n_max"], sub["tok_s_median"], marker="o",
                    color=TASK_COLOR[task], label=TASK_LABEL[task], linewidth=2)
        axes[1].plot(sub["n_max"], sub["acceptance_pooled"] * 100, marker="o",
                    color=TASK_COLOR[task], label=TASK_LABEL[task], linewidth=2)

    axes[0].set_xlabel("draft 長度（--spec-draft-n-max）", fontsize=10)
    axes[0].set_ylabel("tokens/sec（中位數）", fontsize=10)
    axes[0].set_title("生成速度", fontsize=11)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks([2, 4, 8, 16])
    axes[0].set_xticklabels(["2", "4", "8", "16"])

    axes[1].set_xlabel("draft 長度（--spec-draft-n-max）", fontsize=10)
    axes[1].set_ylabel("接受率（%，pooled）", fontsize=10)
    axes[1].set_title("接受率", fontsize=11)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks([2, 4, 8, 16])
    axes[1].set_xticklabels(["2", "4", "8", "16"])
    axes[1].legend(fontsize=8, loc="best")

    fig.suptitle("Tier B：draft 長度對速度與接受率的影響（llama.cpp, temp=0）",
                fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "03_draft_length_scan.png", bbox_inches="tight")
    plt.close(fig)


def fig4_model_size_comparison():
    """8B vs 14B：draft 開啟時的加速倍率（llama.cpp, temp=0）。"""
    bct = pd.read_csv(AGG / "by_config_task.csv")
    bct = bct[(bct["engine"] == "llamacpp") & (bct["temperature"] == 0.0)]

    def speedup_by_task(base_cfg, draft_cfg):
        out = {}
        for task in TASK_ORDER:
            b = bct[(bct["config_id"] == base_cfg) & (bct["task"] == task)]["tok_s_median"]
            d = bct[(bct["config_id"] == draft_cfg) & (bct["task"] == task)]["tok_s_median"]
            if len(b) and len(d):
                out[task] = d.iloc[0] / b.iloc[0]
        return out

    s8b = speedup_by_task("base-t0", "draft-t0")
    s14b = speedup_by_task("14b-base-t0", "14b-draft-t0")

    x = np.arange(len(TASK_ORDER))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(x - w/2, [s8b[t] for t in TASK_ORDER], w, label="8B (Q4_K_M)",
          color="#0072B2")
    ax.bar(x + w/2, [s14b[t] for t in TASK_ORDER], w, label="14B (Q4_K_M)",
          color="#D55E00")
    ax.axhline(1.0, color="#555555", linewidth=1, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([TASK_LABEL[t] for t in TASK_ORDER], fontsize=9)
    ax.set_ylabel("加速倍率", fontsize=10)
    ax.set_title("模型大小對加速倍率的影響（llama.cpp, temp=0）", fontsize=12, pad=10)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "04_model_size_comparison.png")
    plt.close(fig)


def fig5_draft_vs_ngram():
    """draft-simple vs ngram-mod：兩種免/含 draft 模型的自我投機解碼比較。"""
    bct = pd.read_csv(AGG / "by_config_task.csv")
    llc0 = bct[(bct["engine"] == "llamacpp") & (bct["temperature"] == 0.0)]

    def speedup_by_task(draft_cfg, base_cfg="base-t0"):
        out = {}
        for task in TASK_ORDER:
            b = llc0[(llc0["config_id"] == base_cfg) & (llc0["task"] == task)]["tok_s_median"]
            d = llc0[(llc0["config_id"] == draft_cfg) & (llc0["task"] == task)]["tok_s_median"]
            if len(b) and len(d):
                out[task] = d.iloc[0] / b.iloc[0]
        return out

    s_draft = speedup_by_task("draft-t0")
    s_ngram = speedup_by_task("ngram-t0")

    x = np.arange(len(TASK_ORDER))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(x - w/2, [s_draft[t] for t in TASK_ORDER], w,
          label="draft-simple (Qwen3-0.6B)", color="#0072B2")
    ax.bar(x + w/2, [s_ngram[t] for t in TASK_ORDER], w,
          label="ngram-mod（免 draft 模型，零 VRAM 成本）", color="#009E73")
    ax.axhline(1.0, color="#555555", linewidth=1, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([TASK_LABEL[t] for t in TASK_ORDER], fontsize=9)
    ax.set_ylabel("加速倍率", fontsize=10)
    ax.set_title("Draft 模型 vs Ngram 免 draft 模式（llama.cpp, 8B, temp=0）", fontsize=12, pad=10)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "05_draft_vs_ngram.png")
    plt.close(fig)


def fig6_losslessness():
    """rep 內部一致性 vs 跨 config 一致性，按 tier/engine 分組長條圖。"""
    rep = pd.read_csv(AGG / "losslessness_rep_determinism.csv")
    cross = pd.read_csv(AGG / "losslessness_cross_config.csv")

    rep_g = rep.groupby(["tier", "engine"])["rep_consistent"].mean()
    cross_g = cross.groupby(["tier", "engine"])["cross_config_match"].mean()

    groups = sorted(set(rep_g.index) | set(cross_g.index),
                    key=lambda x: (x[0], x[1]))
    labels = [f"Tier {t}\n{ENGINE_LABEL[e]}" for t, e in groups]
    rep_vals = [rep_g.get(g, np.nan) * 100 for g in groups]
    cross_vals = [cross_g.get(g, np.nan) * 100 for g in groups]

    x = np.arange(len(groups))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x - w/2, rep_vals, w, label="Rep 內部一致性（同 config 重複呼叫）",
          color="#0072B2")
    ax.bar(x + w/2, cross_vals, w, label="跨 config 一致性（base vs draft，已去除 rep 雜訊）",
          color="#D55E00")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("逐位元一致比例（%）", fontsize=10)
    ax.set_ylim(0, 112)
    ax.set_title("temp=0 無損性拆解：GPU 雜訊基準線 vs 投機解碼是否多引入分岔",
                fontsize=11, pad=35)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.13),
             ncol=2, frameon=False)
    ax.axhline(100, color="#999999", linewidth=0.8, linestyle=":")
    fig.tight_layout()
    fig.savefig(FIG / "06_losslessness.png")
    plt.close(fig)


def main() -> None:
    fig1_speedup_heatmap()
    print("-> 01_speedup_matrix.png")
    fig2_acceptance_vs_speedup()
    print("-> 02_acceptance_vs_speedup.png")
    fig3_draft_length_scan()
    print("-> 03_draft_length_scan.png")
    fig4_model_size_comparison()
    print("-> 04_model_size_comparison.png")
    fig5_draft_vs_ngram()
    print("-> 05_draft_vs_ngram.png")
    fig6_losslessness()
    print("-> 06_losslessness.png")
    print("done.")


if __name__ == "__main__":
    main()
