# Qwen3.8-27B RTX 4090 投機解碼實測

## 結論

Qwen3.8-27B Q4_K_M 在單張 RTX 4090 24 GB 上可用原生 MTP；8K 四類任務
的同 prompt 中位數加速為 **1.45x–2.73x**。16K 與 32K 也在不降低 context、
`-ngl 999`、Q8 KV、`fit: false` 的條件下成功生成。這些參數要求全部 layers
GPU offload，成功與 VRAM 觀測也與 full-GPU residency 相容；但 raw 未保存
llama.cpp startup 的 `offloaded X/X layers` 行，因此不把它寫成逐 layer 已直接
attest。MTP 最適合 code/JSON，但在這個 27B target 上，翻譯與創作也有明確正加速。

橋接組同時驗證了 target 成本效應：0.6B draft 對 8B 的 code/JSON 只有
1.08x/1.12x，對 14B 則提升到 1.51x/1.56x；創作仍明顯變慢。
`ngram-mod` 對三個 target 的 code 都有價值，但其他任務大致持平或小退，
且 0/0 proposal 是內容依賴方法的真實結果，不可隱藏。

**專案建議：** Qwen3.8-27B 在這張卡上預設開原生 MTP，特別是
code/JSON；16K/32K 可開，但應保留 VRAM 裕度監控。8B/14B + 0.6B
draft 只建議對結構化任務啟用，不要對創作全局開啟。N-gram 宜作
code-oriented 的低 VRAM 選項，不應根據 acceptance 或少數 prompt 盲目全局開啟。

## 實驗合約與完成 gate

所有正式結果都來自三個固定 canonical files，不從目錄 glob 選取：

- core：576 cells（3 configs × 4 tasks × 16 prompts × 3 epochs）
- bridge：1,152 cells（6 configs × 4 tasks × 16 prompts × 3 epochs）
- context：48 cells（4 configs × 4 tasks × 1 prompt × 3 epochs）

`completion_gate.json` 結果為 **passed=true**：1,776/1,776 每個 cell 正好一筆
可用 success，0 正式 failure，0 duplicate，8/8 必要 baseline/candidate
比較完整，1,776/1,776 非空且有正 throughput。`failures.csv` 只包含
header，沒有正式失敗資料。

從 clone 重建 gate 不需 GPU：執行 `uv run python scripts/analyze_extension.py`，
預期輸出 `completion gate: True`；再執行
`git diff --exit-code -- results/qwen38/aggregated`，可驗證提交的聚合檔與
canonical raw 重算結果 byte-for-byte 相同。Analyzer 明確輸出 LF，且
`.gitattributes` 將五個 derived artifacts 固定為 `eol=lf`，避免作業系統換行造成假差異。

## Cold / warm 與 total latency 邊界

每個 config 的每個 epoch 都會啟動新 server，先記錄載入前/後 VRAM，再做
2 次固定 `Say OK.` warm-up；這些 warm-up 不寫入 formal request cells。
因此表格中的三個 epochs 是「各自 cold load 後的 warm requests」，不是
把第一個 cold request 與後續 warm request 混在同一統計。Cold load 時間沒有
偽裝成 decode 效能；啟動、載入或 warm-up 失敗只進 diagnostic/failure
evidence。

`total_client_ms` 是從 client 發出正式 request 到收完 response 的總延遲，
包含 TTFT、prefill/decode 與 request overhead，但不包含模型 cold load 與上述
warm-up。下表為 8K core 每 config/task 48 筆的中位數；bridge 與
16K/32K 的全部中位數也收錄在 `by_config_task.csv` 的
`total_client_ms_median` 欄。

| task | base total ms | MTP total ms | n-gram total ms |
|---|---:|---:|---:|
| code | 4,819.7 | 2,108.2 | 2,536.8 |
| creative_zh | 12,523.0 | 8,717.7 | 12,105.6 |
| json_extract | 2,981.1 | 1,457.0 | 3,389.0 |
| translation_en_zh | 5,103.5 | 3,296.3 | 5,036.5 |

所有 1,776 筆 formal rows 的 `total_client_ms`、TTFT 與 tok/s 皆為正數；
啟動參數也全部保持 `-ngl 999`、`--parallel 1`、Q8 KV、
`--fit off` 與 `--no-mmproj`，沒有設定或記錄到 partial/CPU-offload fallback；
layer residency 的證據限制如結論所述。

## 8K 核心結果：Qwen3.8-27B

表中 tok/s 與 TTFT 為每 config/task 48 筆的中位數；speedup 是先對每個
prompt 取三 epoch 中位數，再取 candidate/base 比值的中位數。95% CI
為固定 seed `20260823`、10,000 次 prompt bootstrap。Acceptance 為 pooled
`accepted/drafted`。

| task | base tok/s | base TTFT ms | MTP tok/s | MTP TTFT ms | MTP speedup [95% CI] | MTP acceptance | n-gram tok/s | n-gram TTFT ms | n-gram speedup [95% CI] | n-gram acceptance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 38.39 | 476.0 | 104.01 | 485.9 | 2.727 [2.638, 2.745] | 97.9% | 69.20 | 466.9 | 1.787 [1.639, 1.954] | 74.7% |
| creative_zh | 38.41 | 436.8 | 55.63 | 467.7 | 1.447 [1.417, 1.463] | 34.4% | 38.77 | 434.0 | 1.007 [1.002, 1.022] | 0/0 |
| json_extract | 38.46 | 521.9 | 104.32 | 522.9 | 2.709 [2.675, 2.729] | 99.3% | 38.85 | 499.5 | 1.008 [1.003, 1.021] | 0/192 = 0.0% |
| translation_en_zh | 38.31 | 509.5 | 65.52 | 509.6 | 1.721 [1.628, 1.750] | 47.0% | 38.68 | 469.8 | 1.006 [0.998, 1.021] | 0/0 |

Qwen3.8 原生 MTP 是單一 Q4 GGUF 內建的模型能力，**沒有另外的
draft GGUF**。MTP 的 loaded VRAM 任務中位數約 19,595 MiB，比 base
18,735 MiB 多約 860 MiB。

## 8K 橋接結果：Qwen3-8B/14B + Qwen3-0.6B draft

### Qwen3-8B

| task | base tok/s / TTFT ms | draft tok/s / TTFT ms | draft speedup [95% CI] | acceptance | n-gram tok/s / TTFT ms | n-gram speedup [95% CI] | acceptance |
|---|---:|---:|---:|---:|---:|---:|---:|
| code | 118.86 / 60.2 | 126.40 / 102.7 | 1.076 [1.033, 1.120] | 91.8% | 204.44 / 62.9 | 1.710 [0.995, 1.856] | 71.2% |
| creative_zh | 119.78 / 59.5 | 65.19 / 100.6 | 0.553 [0.533, 0.569] | 31.9% | 117.75 / 60.3 | 0.984 [0.977, 0.994] | 10.9% |
| json_extract | 119.34 / 70.5 | 133.76 / 115.7 | 1.115 [1.098, 1.133] | 97.7% | 117.24 / 76.5 | 0.977 [0.967, 0.988] | 0/0 |
| translation_en_zh | 119.29 / 65.6 | 79.14 / 104.5 | 0.664 [0.625, 0.684] | 44.2% | 116.38 / 65.7 | 0.978 [0.962, 0.989] | 0/0 |

### Qwen3-14B

| task | base tok/s / TTFT ms | draft tok/s / TTFT ms | draft speedup [95% CI] | acceptance | n-gram tok/s / TTFT ms | n-gram speedup [95% CI] | acceptance |
|---|---:|---:|---:|---:|---:|---:|---:|
| code | 74.79 / 78.8 | 112.56 / 116.0 | 1.512 [1.394, 1.569] | 90.3% | 136.04 / 76.0 | 1.812 [1.402, 2.015] | 71.2% |
| creative_zh | 74.99 / 73.8 | 57.53 / 108.8 | 0.773 [0.753, 0.784] | 30.1% | 73.82 / 71.4 | 0.984 [0.970, 1.001] | 0/0 |
| json_extract | 74.02 / 93.6 | 116.58 / 131.8 | 1.560 [1.521, 1.609] | 97.3% | 72.98 / 92.0 | 0.983 [0.970, 0.990] | 0/0 |
| translation_en_zh | 74.51 / 84.7 | 72.15 / 118.5 | 0.978 [0.904, 1.042] | 45.2% | 72.62 / 83.2 | 0.989 [0.967, 1.002] | 0/0 |

傳統 draft 的 TTFT 增加約 34–45 ms，因此即使 code/JSON acceptance 高，8B
target 的 decode 收益仍只是溫和。14B target 的驗證成本較高，同一 0.6B
draft 才產生較大加速。這是舊 Tier A–F 結論的直接新引擎錨點；
舊 Tier A–F 數據仍是 historical，不與新引擎數值當成同一實驗池。

## N-gram proposal coverage：0/0 是結果，不是遺失值

固定 b10588 的 SSE timings 在 `n_draft_tokens == 0` 時不輸出兩個 draft
欄位。原始 SSE 對照證據顯示：`cw-16` 的 final timings 沒有兩欄，
`code-07` 則有 `draft_n=128` / `accepted=109`；引擎原始碼也只在
`n_draft_tokens > 0` 時序列化。因此分析層只將 **n-gram 且兩欄同時
缺少**正規化為 0/0；單邊缺欄、draft-simple 或 MTP 缺欄仍是阻斷錯誤。
舊 core raw 有 147 筆這類雙缺欄，canonical raw 未被改寫。

| config | task | active rows / 48 | drafted | accepted | pooled acceptance |
|---|---|---:|---:|---:|---:|
| Qwen3.8-27B n-gram | code | 42 | 5,184 | 3,870 | 74.7% |
|  | creative_zh | 0 | 0 | 0 | 0/0 |
|  | json_extract | 3 | 192 | 0 | 0.0% |
|  | translation_en_zh | 0 | 0 | 0 | 0/0 |
| Qwen3-8B n-gram | code | 30 | 3,840 | 2,733 | 71.2% |
|  | creative_zh | 3 | 192 | 21 | 10.9% |
|  | json_extract | 0 | 0 | 0 | 0/0 |
|  | translation_en_zh | 0 | 0 | 0 | 0/0 |
| Qwen3-14B n-gram | code | 36 | 4,608 | 3,282 | 71.2% |
|  | creative_zh | 0 | 0 | 0 | 0/0 |
|  | json_extract | 0 | 0 | 0 | 0/0 |
|  | translation_en_zh | 0 | 0 | 0 | 0/0 |

三個 n-gram config 的 pooled drafted 都大於 0；全體為 14,016 drafted /
9,906 accepted，114/576 rows 有 proposal。這證明方法有實際工作，但也
明確顯示 proposal coverage 高度依賴內容。

## 16K / 32K context 可行性

| context / task | base tok/s / TTFT ms | MTP tok/s / TTFT ms | speedup [95% CI] | MTP acceptance |
|---|---:|---:|---:|---:|
| 16K code | 34.41 / 7,646 | 92.91 / 8,557 | 2.700 [2.700, 2.700] | 100.0% |
| 16K creative_zh | 36.62 / 9,620 | 51.65 / 10,220 | 1.411 [1.411, 1.411] | 37.9% |
| 16K json_extract | 35.72 / 6,771 | 84.90 / 7,758 | 2.377 [2.377, 2.377] | 100.0% |
| 16K translation_en_zh | 35.58 / 7,590 | 58.37 / 8,739 | 1.641 [1.641, 1.641] | 49.9% |
| 32K code | 33.79 / 16,087 | 78.00 / 17,254 | 2.308 [2.308, 2.308] | 100.0% |
| 32K creative_zh | 33.43 / 18,014 | 43.14 / 20,040 | 1.290 [1.290, 1.290] | 33.3% |
| 32K json_extract | 33.09 / 16,219 | 72.56 / 16,337 | 2.193 [2.193, 2.193] | 100.0% |
| 32K translation_en_zh | 33.34 / 15,971 | 47.98 / 20,840 | 1.439 [1.439, 1.439] | 47.2% |

16K 的 constructed user tokens 為 15,802–16,058，32K 為 32,186–32,442，都在
預留 generation budget 內。48/48 成功，每筆 `n_ctx` 與 target 正確、TTFT
與 decode 皆正值。啟動參數保持 `-ngl 999 --parallel 1 --flash-attn on
--cache-type-k q8_0 --cache-type-v q8_0 --fit off --no-mmproj`，因此成功生成
加上 VRAM 觀測支持 24 GB 下的 full-GPU-intended feasibility，沒有 OOM 或
abort。因未保存 startup `offloaded X/X layers` 行，不能把「實際逐 layer residency」
與「要求全 offload 且成功」混寫成同一層級的證據。

Context 每個 task 只有一個不同 prompt（雖有 3 epochs），所以 bootstrap CI
退化成單點；這些數值是 feasibility evidence，不是廣泛 long-context
效果的穩健區間估計。

## VRAM

下表為 `by_config_task.csv` 四個 task 中位數的範圍（MiB）。Loaded 與 peak
是不同監測階段，不應把個別 loaded > peak 的數值解讀為記憶體倒退。

| config | loaded | request peak | load delta from before | peak delta from before |
|---|---:|---:|---:|---:|
| Qwen3-8B base | 7,607 | 7,617–7,620 | 5,614 | 5,626 |
| Qwen3-8B + 0.6B draft | 9,143 | 9,167–9,168 | 7,154 | 7,180–7,182 |
| Qwen3-8B n-gram | 7,602 | 7,618 | 5,614 | 5,630 |
| Qwen3-14B base | 11,383 | 11,397 | 9,433 | 9,438 |
| Qwen3-14B + 0.6B draft | 12,906 | 12,932 | 10,965 | 10,991 |
| Qwen3-14B n-gram | 11,404 | 11,420–11,454 | 9,425 | 9,441–9,443 |
| Qwen3.8-27B 8K base | 18,735 | 18,758–18,764 | 17,045 | 17,071 |
| Qwen3.8-27B 8K MTP | 19,595 | 19,641 | 17,881 | 17,936 |
| Qwen3.8-27B 8K n-gram | 18,864 | 18,902–18,917 | 17,032 | 17,084–17,108 |
| Qwen3.8-27B 16K base | 19,430 | 19,396–19,496 | 17,445 | 17,431–17,501 |
| Qwen3.8-27B 16K MTP | 20,262 | 20,272–20,376 | 18,146 | 18,188–18,331 |
| Qwen3.8-27B 32K base | 19,958 | 20,069–20,186 | 17,942 | 18,016–18,114 |
| Qwen3.8-27B 32K MTP | 21,005 | 21,025–21,212 | 18,900 | 18,962–19,087 |

## 結構品質

- 非空輸出：1,776/1,776。
- JSON structural-valid：444/444（100%）。其中可對原輸出直接
  `json.loads` 的是 **417/444（93.9%）**，不是 100%。另 27/444（6.1%）
  是只含一個完整 `json` fence、無前後 prose/trailing payload，且 fence
  payload 可解析；全部來自 core 的 `js-03`/`js-07`/`js-15`、3 configs
  × 3 epochs。多 fence、前後 prose、截斷或 malformed payload 仍失敗。
- 明確 Python prompts：282/282 產生可編譯 Python 語法。
- 明確 JavaScript prompts：162/162 **全部標為語法未驗證**，沒有隱含當作通過。

上述只是非空、JSON 結構與 Python 語法檢查；**不是語意品質、事實正確性、
翻譯品質或程式功能正確性的證明**。

## 失敗、重試與證據保留

Formal analysis 排除但完整盤點 1,492 筆 diagnostic records：

- `qwen38_smoke.jsonl`：6 筆，含原始 cold-load timeout 1 筆與後續成功。
- `qwen38_core_attempt-failed-20260823T095700Z.jsonl`：334 筆，含間歇性
  llama.cpp SIGABRT 導致的 5 筆 error。
- `qwen38_bridge_attempt-failed-20260823T124408Z.jsonl`：1,152 筆請求都成功，
  但當時的解析器將引擎在 n-gram 0 proposal 時省略的兩欄留為 null，
  所以整次嘗試保留為失敗證據，修正後從空 canonical path 完整重跑
  1,152 cells，沒有直接修改 raw。

Diagnostic inventory 共有 6 筆 status=error（smoke 1 + core 5）；bridge 的
rejected attempt 是方法證據失敗，不是 request status error。

## 引擎、模型與資源來源

- [Qwen/Qwen3.8-27B 官方模型](https://huggingface.co/Qwen/Qwen3.8-27B)與
  [Apache-2.0 license](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/LICENSE)；
  本次量化檔來自 [bartowski/Qwen3.8-27B-GGUF pinned revision](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF/tree/f0eec4a4bb4975114a030d048952d83c0a53c034)，
  metadata 同樣標示 Apache-2.0，base model 指向官方 Qwen artifact。
- [llama.cpp](https://github.com/ggml-org/llama.cpp) 為
  [MIT license](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE)；實測固定
  [tag `b10588`](https://github.com/ggml-org/llama.cpp/releases/tag/b10588)，commit
  `70adb1b4cea5ee39f867792c78dc59320921eda7`，binary 17,920 bytes，SHA256
  `6fa8ce1468149395e53ce46132b5fb3c6a4a632937b1abb9667e59e753a5312b`。
- Qwen3.8-27B Q4_K_M：17,772,537,440 bytes，SHA256
  `e103abf9d914d1d7b2f2592f055f2759a71195c350a01c135f71aaae86bca52b`。
- Qwen3-8B Q4_K_M：5,027,783,488 bytes，SHA256
  `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`。
- Qwen3-14B Q4_K_M：9,001,752,960 bytes，SHA256
  `500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0`。
- Qwen3-0.6B Q8_0：639,446,688 bytes，SHA256
  `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`。

橋接三個舊模型是 Task 7 用 read-only `stat`/SHA256 重新獨立驗證，
runner evidence 沒有記錄下載動作。唯一由 pinned acquisition contract 要求的
新模型 transfer 是 Qwen3.8 **17,772,537,440 bytes（17.773 GB / 16.552 GiB）**；
「Task 7 未另行下載」屬 operator audit note，不是 tracked runner record 可獨立證明的量測。
舊 llama.cpp/model paths 沒有被當作寫入目標。Vision/mmproj 明確不在範圍內，
所有正式啟動都是 text-only/`--no-mmproj`。

## 執行時間與 artifacts

Repo 沒有提交外部 shell/PTY command timer ledger，因此不把先前 local operator
console 所記的 command wall time 當成可獨立重現的正式證據。Canonical raw 可直接
重算的是每筆 `total_client_ms` 總和：core 3,100.347 s、bridge 2,688.069 s、
context 881.713 s，合計 **6,670.129 s（1.853 h）**。因為 `--parallel 1`，這是
formal requests 的可追溯執行時間；它明確排除 cold load、warm-up、config 間重啟、
diagnostic attempts 與人工對照，所以只是整體 GPU 作業時間的下界，不是假精確總數。

Canonical raw artifacts（原始私有檔案；公開 repo 不含這些 bytes，無法重算）：

| file | bytes | SHA256 |
|---|---:|---|
| `qwen38_core.jsonl` | 8,428,638 | `d51e2e28cca3205f6647e5ddf774834199fbf9d8280485491a7dba349182b2f8` |
| `qwen38_bridge.jsonl` | 11,020,241 | `40d22b6ec540c4014214e147b8a48617af43ec134dc3172a9c4bb847302c46b8` |
| `qwen38_context.jsonl` | 696,436 | `fdc1bb7c0eedd61f4bb434c29cb976d5980017332c5b21c2463b5a783487eb2a` |

公開副本已去識別並以 LF 儲存，bytes 與 SHA256 如下：

| file | bytes | SHA256 |
|---|---:|---|
| `qwen38_core.jsonl` | 8,280,606 | `ed025612b901e44e2a2fbafc35ebf218a5c28ca7ab55cb417c3f9abba1db160b` |
| `qwen38_bridge.jsonl` | 10,723,025 | `a7cc708ed602ba5abe93458833f91f4849611539fd8638aa7084156e22f53132` |
| `qwen38_context.jsonl` | 684,100 | `d79fe2a7aeddb41952a8edf074c72c48fa69942b238f9a9005b5dbe2a111c416` |

這三個公開副本現由 `configs/qwen38_canonical_sources.json` 同時鎖定 path、bytes、
SHA256、experiment 與原始 runner commit（原始檔案的值另記在 `original_canonical`）。
Formal analysis 會先驗證這些來源，再由
frozen experiment/prompt/model/runtime manifests 重建完整 1,776-cell schedule，並逐筆重算
config/prompt/engine/model provenance、`run_id` 與 content SHA256；多筆、少筆或篡改均直接
reject。`.gitattributes` 以 `* text=auto eol=lf` 固定換行，所以 Windows/Linux clone
都會得到與公開副本 hash 一致的 worktree bytes，不再依賴使用者的 `core.autocrlf`。
公開副本只替換本機路徑前綴、改用精簡 JSON 序列化並統一換行，沒有改寫量測值，
逐檔紀錄見 `release/TRANSFORMATION_MANIFEST.json`；`by_config_task.csv` 只新增從原有
raw 重產的 `total_client_ms_median` 欄。（2026-12-22 更正：原文只列原始私有檔案的值，
並寫 raw JSONL 的 checkout 固定為 CRLF、與該表 hash 一致。）

Rejected bridge artifact（原始私有檔案）：11,022,061 bytes，SHA256
`f459ae038463e3e9918428c86c9a80b580ffc874d58f4a8b7d64bb681e2f4b00`；公開副本為
10,724,845 bytes，SHA256 `ffccc7c2b30e7fddc13e9fdf0497cbaae138d9a7212a8ca74b6784eb873c7afa`。
正式聚合輸出在 `results/qwen38/aggregated/`，不會改寫 legacy
`results/aggregated/`。

## Repository / 公開邊界 checkpoint

（2026-12-22 更正：本節原為發布前的 checkpoint，寫 repo 沒有 remote、tag、Release 與
授權檔，raw 尚未去識別；以下改為公開 repo 的現況。）

- **Qwen3.8 extension** 在公開 GitHub repo 的 `main`，並有 Release `v0.1.0`；沒有
  Hugging Face 上傳。Legacy Phase 0–1 的 HF results dataset 是另外發布的，其
  `hf_publish_fix/` 勘誤 helper 不在公開 repo；兩者不可和本次 extension 的發布狀態混為一談。
- Git 沒有追蹤 `.gguf`、`.safetensors`、模型 `.bin`、`.env`、cache 或
  worktree scratch。Qwen3.8 權重仍只在獲准的 WSL 模型目錄。
- 此 checkpoint 採 25 MiB/檔作為保守的「大型 Git artifact」稽核門檻；
  tracked files 沒有任何一檔超過門檻。Qwen3.8 raw JSONL 是已鎖定 hash 的
  可重現 evidence，公開副本合計 35,221,134 bytes，最大單檔 10,724,845 bytes；
  這些不包含模型權重、cache、token、金鑰或 credential。
- 公開的 formal/diagnostic raw 與 manifests 是 sanitized publication copy：本機 WSL 路徑的
  home 前綴已換成 `/home/benchmark-user`，量測欄位與 provenance 未改；原始 canonical raw
  不在公開 repo。
- 第三方 artifact 授權不會自動替本專案的程式碼、文件與結果資料授權；本 repo
  依路徑授權：程式碼為 MIT，文件與聚合結果為 CC BY 4.0，raw 模型輸出另有說明，
  範圍見 `LICENSE_SCOPE.md`。

## 限制

- 這是單機、單 GPU、特定 quant、特定 llama.cpp commit 的結果，不應
  直接外推到其他硬體或引擎。
- Context 每 task 只有一 prompt；CI 不能表示 prompt 多樣性。
- TTFT 是 client-observed，decode tok/s 來自引擎 timings，兩者不是同一延遲定義。
- 結構驗證不是語意品質證明；JavaScript 語法未驗證。
- 舊 Tier A–F 保留為 historical reference；新橋接組才是與 Qwen3.8
  同一 b10588/Method-v2 方法下的直接 anchor。
