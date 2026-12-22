---
license: cc-by-4.0
language:
- en
- zh
tags:
- speculative-decoding
- llama.cpp
- lm-studio
- gguf
- inference-benchmark
- rtx-4090
- qwen3
- llama-3
pretty_name: Speculative Decoding Benchmark (RTX 4090)
size_categories:
- 1K<n<10K
---

# Speculative Decoding Benchmark — RTX 4090

**TL;DR**: 4,576 benchmark runs measuring speculative decoding speedup/acceptance rate
across llama.cpp and LM Studio, Qwen3 (8B/14B) and Llama-3.1-8B target models, on a
single consumer RTX 4090 (24GB). Structured tasks (code, JSON) usually gain from a
traditional draft model. The draft-free `ngram-mod` self-speculative mode reaches 2.8x
as the median of three back-to-back runs of each prompt; on the first run only code was
faster (1.76x), while JSON stayed at baseline (0.99x). Open-ended tasks (creative
writing, translation) with a traditional draft model are usually a net slowdown on a
fast 8B target. Full analysis, figures, and reproduction steps:
see the `docs/EVAL_REPORT.md` and `docs/PLAN.md` snapshots bundled with this
legacy dataset. The legacy reports and a later Qwen3.8-27B study are in
https://github.com/kuotunyu/qwen38-speculative-decoding-benchmark.

## 這是什麼

在 RTX 4090（24GB，Win11+WSL2）上，用 llama.cpp 與 LM Studio 兩個推論引擎，實測投機解碼
（speculative decoding）在 4 種任務（程式碼補全、英翻繁中、繁中創意寫作、JSON 結構化抽取）上
的加速倍率、接受率、VRAM 增量、以及 temp=0 無損性。完整方法論、發現、與圖表見本 dataset
隨附的 `docs/EVAL_REPORT.md` / `docs/PLAN.md` 快照；`DESIGN.md` 在 GitHub repo。

## 內容

- `raw/*.jsonl`（7 個檔案，4,576 筆原始請求記錄）：每筆含 config、prompt、sampling 參數、
  生成內容、SHA256、tokens/sec、接受率、VRAM 峰值等完整欄位
  - `tier_a_core.jsonl` — llama.cpp 核心矩陣（Qwen3-8B Q4_K_M，有/無 draft × temp 0/0.8）
  - `tier_a_core_lmstudio.jsonl` — 同上，LM Studio 鏡像
  - `tier_b_draftlen.jsonl` — draft 長度掃描（n_max ∈ {2,4,8,16}）
  - `tier_c_quant.jsonl` — target 量化對照（Q8_0）
  - `tier_d_large.jsonl` — 大 target 對照（Qwen3-14B）
  - `tier_e_ngram.jsonl` — ngram-mod 免 draft 自投機解碼對照
  - `tier_f_llama.jsonl` — Llama-3.1-8B + Llama-3.2-1B 家族對照
- `aggregated/*.csv`（5 個檔案）：聚合後的統計數據（中位數、IQR、接受率、無損性拆解），
  EVAL_REPORT.md 的表格與圖表直接由這些檔案產生
- `figures/*.png`（6 張）：EVAL_REPORT.md 引用的圖表
- `docs/PLAN.md` / `docs/EVAL_REPORT.md`：實驗設計、方法論限制、完整分析的文件快照

## 硬體與版本

| 項目 | 值 |
|---|---|
| GPU / 驅動 | RTX 4090 24GB / 591.86 |
| 作業系統 | Windows 11 + WSL2 |
| llama.cpp | commit `e3546c7`（2026-07-11），CUDA |
| LM Studio | 0.4.19，runtime `llama.cpp-win-x86_64-nvidia-cuda12-avx2@2.24.0` |

結果高度依機器而異，勿直接外推到其他硬體/版本。

## 授權與歸屬

本卡的 CC-BY-4.0 僅涵蓋既有 Phase 0–1、4,576-row HF dataset（統計數據、
聚合結果、圖表與隨附文件），不代表 GitHub repo 的授權（該 repo 依路徑授權，
見其 `LICENSE_SCOPE.md`），也不涵蓋後來的 Qwen3.8 extension。

`raw/*.jsonl` 的 `content` 欄位含模型生成文字，來源模型授權各自獨立：
- Qwen3 系列（Qwen3-8B、Qwen3-14B、Qwen3-0.6B）：Apache 2.0
- Llama-3.1-8B-Instruct、Llama-3.2-1B-Instruct：Llama 3.1/3.2 Community License
  （依授權條款標示 **Built with Llama**）

Prompt 集（`prompts/`）為本專案原創撰寫或公有領域內容。

## 引用

若使用本 dataset，請引用本 dataset card 與本次實測的硬體/版本聲明。
