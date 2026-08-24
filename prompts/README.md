# Prompt 集（v1，凍結於 Phase 2 開跑前）

4 個任務 × 16 個固定 prompt。**全部為本專案原創撰寫**（無版權文本；翻譯任務的英文源文為原創、JSON 抽取的來源文本為虛構），格式為每任務一個 `prompts.jsonl`（欄位：`id`、`topic`、`user`）。

| 任務 | 目錄 | 假設接受率 | max_tokens |
|---|---|---|---|
| 程式碼補全（Python 10 + JS 6） | `code/` | 高 | 256 |
| 英翻繁中（原創英文段落 120-180 words） | `translation_en_zh/` | 中 | 256 |
| 繁中創意寫作（開放式，台灣在地+奇幻/科幻） | `creative_zh/` | 低 | 512 |
| JSON 結構化抽取（前 8 扁平、後 8 巢狀，埋干擾資訊） | `json_extract/` | 高 | 256 |

system prompt 全任務統一（見 `configs/tasks.yaml`），跨任務差異只來自 user prompt。
