# EVAL_REPORT — 投機解碼在 RTX 4090 上的實測結果

## 0. 測試環境

| 項目 | 內容 |
|---|---|
| GPU | NVIDIA RTX 4090 24GB |
| 作業系統 | Windows 11 + WSL2（distro `Ubuntu-bench`） |
| GPU 驅動 | 591.86 |
| CUDA toolkit | 12.9 / 13.1 |
| llama.cpp | 自建（commit `e3546c7`，2026-07-11，`GGML_CUDA=ON`，`CUDA_ARCHITECTURES=89`） |
| LM Studio | 0.4.19（runtime `llama.cpp-win-x86_64-nvidia-cuda12-avx2@2.24.0`） |
| Target 模型 | Qwen3-8B（Q4_K_M / Q8_0）、Qwen3-14B（Q4_K_M）、Llama-3.1-8B-Instruct（Q4_K_M） |
| Draft 模型 | Qwen3-0.6B（Q8_0，固定）、Llama-3.2-1B-Instruct（Q8_0） |
| 任務 | 程式碼補全、英翻繁中、繁中創意寫作、JSON 結構化抽取（各 16 條固定 prompt） |

**一句話結論**：在 4090 這種快 GPU 上，投機解碼值不值得開，主要由「任務是否有結構化重複」與「draft/verify 是否幾乎免費」決定——接受率本身不是可靠的判斷依據。結構化任務（程式碼、JSON）用傳統 draft 模型多半有加速；`ngram-mod` 免 draft 模式的最高 2.8x 則含同一 prompt 連續執行 3 次的效果，第一次執行時只有程式碼加速（1.76x），JSON 與 baseline 持平（0.99x，見第 6 節）。傳統 draft 模型在開放式任務（創意寫作、翻譯）上，即使接受率看起來不低，也大機率是負優化；唯一能穩定把開放式任務往正的方向推的槓桿，是換一個更慢的 target 模型。（2026-12-22 更正：原文寫結構化任務搭配 `ngram-mod`「幾乎穩賺（最高 2.8x）」。）

---

## 1. 任務 × 引擎 × Temperature 加速矩陣（Tier A）

對應 `figures/01_speedup_matrix.png`。數字為「加速倍率（接受率）」，加速倍率 = draft-on tok/s 中位數 / draft-off tok/s 中位數（同 prompt 配對後取任務中位數）；接受率為 `draft_n_accepted / draft_n`。

| 任務 | llama.cpp temp=0 | llama.cpp temp=0.8 | LM Studio temp=0 | LM Studio temp=0.8 |
|---|---|---|---|---|
| 程式碼補全 | **1.23x**（94.7%） | 1.20x（94.7%） | **1.85x**（90.9%） | 1.48x（89.6%） |
| 英翻繁中 | 0.75x（44.4%） | 0.74x（43.0%） | 0.78x（75.5%） | 0.67x（73.4%） |
| 繁中創意寫作 | 0.65x（31.9%） | 0.59x（30.0%） | 0.67x（74.0%） | 0.65x（72.2%） |
| JSON 結構化抽取 | **1.28x**（98.7%） | 1.24x（98.7%） | **1.62x**（86.4%） | 1.61x（86.4%） |

四種引擎×temperature 組合方向完全一致：程式碼與 JSON 一律正優化、翻譯與創意寫作一律負優化。LM Studio 在正優化任務上數字更亮眼（1.85x／1.62x），但這與其 draft 預設參數（`n_max=16`）較 llama.cpp（`n_max=3`）寬鬆有直接關係，細節見第 7 節，不宜直接解讀成「LM Studio 引擎更強」。

---

## 2. 接受率 vs 加速倍率：高接受率不代表划算

對應 `figures/02_acceptance_vs_speedup.png`（temp=0 切面）。

llama.cpp 的四個點符合直覺：接受率越高（程式碼 94.7%、JSON 98.7%）加速倍率越高，接受率低（創意寫作 31.9%、翻譯 44.4%）就是負優化。

但 LM Studio 的創意寫作與翻譯打破了這個直覺：**接受率分別高達 74.0% 與 75.5%（llama.cpp 同任務為 31.9% 與 44.4%，約 2.3 倍與 1.7 倍），加速倍率卻仍然是 0.67x 與 0.78x——負優化**。（2026-12-22 更正：原文寫兩者都比 llama.cpp「高出一倍以上」。）原因不是接受率造假，而是接受率門檻本身會隨 draft 參數移動：LM Studio 預設 `n_max=16`（一次起草最多 16 個 token）、`p_min=0.75`（draft 模型信心低於 0.75 就提早停止起草），使得「敢起草的 token」平均品質更高、接受率數字更漂亮；但只要驗證是分批（batched）進行，起草越長，一旦某個位置被拒絕，後面已經算好但沒被接受的 token 就整批浪費掉。要用長 draft 打平這筆帳，需要的接受率門檻比短 draft（llama.cpp 的 `n_max=3`）高得多——74-76% 對短 draft 綽綽有餘，對長 draft 卻仍不夠。**這正是本報告的核心提醒：判斷「值不值得開」不能只看接受率百分比，要連同 draft 長度一起看。**

---

## 3. 投機解碼反而變慢的案例

所有 speedup < 1.0 的組合（涵蓋 Tier A/B/C/D/F，llama.cpp 若無特別註明皆為 temp=0）：

| Tier / 設定 | 任務 | 加速倍率 | 接受率 |
|---|---|---|---|
| A · llama.cpp | 英翻繁中 | 0.75x（t0）/ 0.74x（t08） | 44.4% / 43.0% |
| A · llama.cpp | 繁中創意寫作 | 0.65x（t0）/ 0.59x（t08） | 31.9% / 30.0% |
| A · LM Studio | 英翻繁中 | 0.78x（t0）/ 0.67x（t08） | 75.5% / 73.4% |
| A · LM Studio | 繁中創意寫作 | 0.67x（t0）/ 0.65x（t08） | 74.0% / 72.2% |
| B · n_max=2 | 程式碼補全 | **0.98x** | 89.1% |
| B · n_max=2 | JSON 抽取 | **0.98x** | 98.0% |
| B · n_max=2 | 英翻繁中 | 0.72x | 53.9% |
| B · n_max=2 | 繁中創意寫作 | 0.63x | 38.2% |
| B · n_max=4/8/16 | 英翻繁中 | 0.73x / 0.52x / 0.37x | 39.0% / 22.3% / 11.5% |
| B · n_max=4/8/16 | 繁中創意寫作 | 0.58x / 0.42x / 0.29x | 24.2% / 12.9% / 6.5% |
| C · Qwen3-8B Q8_0 | 繁中創意寫作 | 0.83x | 32.4% |
| C · Qwen3-8B Q8_0 | 英翻繁中 | 0.98x | 44.5% |
| D · Qwen3-14B Q4_K_M | 繁中創意寫作 | 0.82x | 29.5% |
| F · Llama-3.1-8B | 繁中創意寫作 | 0.79x | 40.5% |
| F · Llama-3.1-8B | 英翻繁中 | 0.88x | 49.6% |

兩個結構性觀察：

1. **「繁中創意寫作」在本報告測過的每一個組態（Tier A/B/C/D/F、任何引擎、任何 n_max、任何 temperature）裡沒有一次是正優化**——最好的成績是 8B Q8_0 target 的 0.83x（14B target 為 0.82x），仍未打平。（2026-12-22 更正：原文寫最好的是 14B target。）
2. **Tier B 的 n_max=2（llama.cpp 目前測過最短的 draft 長度）下，連程式碼與 JSON 也是負優化（0.98x）**——代表「draft 開太短」一樣會虧，不是只有「開太長」才會出問題（見第 4 節）。

根本原因與 PLAN.md（收在 [HF dataset 的 `docs/PLAN.md`](https://huggingface.co/datasets/steven0226/speculative-decoding-bench-rtx4090/blob/main/docs/PLAN.md)，GitHub repo 未收錄）的方法論假設一致：8B target 在 4090 這種快 GPU 上 baseline 已經有 ~140 tok/s，draft-then-verify 每一步都要多付一次 draft 模型的前向傳播成本；當任務開放式、接受率低（創意寫作/翻譯的下一個 token 選擇空間大，難以被 0.6B 小模型準確預測）時，多數起草會被拒絕，賠掉的成本比省下的驗證次數還多。

---

## 4. Draft 長度的取捨（Tier B，llama.cpp，temp=0）

對應 `figures/03_draft_length_scan.png`。

| n_max | 程式碼 tok/s（接受率） | 創意寫作 tok/s（接受率） | JSON tok/s（接受率） | 翻譯 tok/s（接受率） |
|---|---|---|---|---|
| 2 | 138.2（89.1%） | 87.6（38.2%） | 139.3（98.0%） | 101.1（53.9%） |
| 4 | 177.5（81.9%） | 80.4（24.2%） | 198.8（95.9%） | 102.6（39.0%） |
| 8 | 196.9（73.0%） | 58.1（12.9%） | 216.7（89.4%） | 73.4（22.3%） |
| 16 | 189.5（55.1%） | 39.5（6.5%） | 269.6（82.5%） | 51.7（11.5%） |

baseline（無 draft）：程式碼 141.3、創意寫作 138.3、JSON 141.6、翻譯 140.6 tok/s。

接受率隨 n_max 增加單調下滑，但下滑速度四個任務差異極大：

- **JSON 抽取**：接受率到 n_max=16 仍有 82.5%，速度持續攀升到全表最高的 269.6 tok/s（1.90x）——這個任務值得開大 n_max。
- **程式碼補全**：接受率在 n_max=8 已掉到 73.0%，速度在 n_max=8（1.39x）見頂，n_max=16 反而略降（1.34x）——**接受率崩得比加速快**的分水嶺出現在 8→16 之間。
- **創意寫作、翻譯**：接受率崩塌最快（n_max=16 時只剩 6.5%／11.5%），創意寫作的速度隨 n_max 增加單調變慢，翻譯在 n_max=4 略升（101.1 → 102.6 tok/s）後也變慢，且**在本報告測過的全部 4 個 n_max 值上都是負優化**，開多短的 draft 都救不回來。（2026-12-22 更正：原文寫兩個任務都單調變慢。）

實務建議：若要跑混合任務、只能設一個固定 n_max，**n_max=4 附近是相對安全的折衷值**——它讓程式碼/JSON 明顯正優化（1.26x／1.41x），同時沒有把創意寫作/翻譯的虧損放大到 n_max=8、16 那麼誇張。但要注意 n_max 不是萬能旋鈕：JSON 這類任務其實開越大越好，開放式任務則是哪個 n_max 都補不回結構性劣勢，真正該做的是直接關閉（`ngram-mod` 對這類任務只在重跑相同 prompt 時才加速，見第 6 節）。

**已知工程限制**：這台 build 的 `--spec-draft-n-max` 存在崩潰邊界——`n_max ≥ 8` 需額外加 `--parallel n_max+8` 安全邊界，且此邊界並非乾淨的靜態門檻（Phase 2 正式跑時 `n_max=4` 在未套用寬鬆邊界前也曾於 warmup 階段崩潰過一次），細節見 `PLAN.md`「Phase 1/2 smoke run 發現」。本報告的 Tier B 數據已在套用寬鬆 `--parallel` 邊界後重新產出，但 Tier A/C/D/F 沿用引擎預設 `--parallel=4` 完整跑完，兩者 tok/s／接受率是否完全可比是工程判斷、未做直接 A/B 驗證。

---

## 5. 模型大小甜蜜點：8B vs 14B（llama.cpp, temp=0）

對應 `figures/04_model_size_comparison.png`。

| 任務 | Qwen3-8B（Q4_K_M） | Qwen3-14B（Q4_K_M） |
|---|---|---|
| 程式碼補全 | 1.23x | **1.65x** |
| 英翻繁中 | 0.75x（負優化） | **1.05x（翻正）** |
| 繁中創意寫作 | 0.65x | 0.82x（仍負優化，但差距明顯縮小） |
| JSON 結構化抽取 | 1.28x | **1.78x** |

**這是本次實驗最乾淨的「target 越慢越划算」證據**：四個任務換成 14B target 後全部變得更划算，其中英翻繁中直接從負優化（0.75x）翻正到 1.05x。原因很直觀——target 模型變大、每步 decode 變慢後，draft 模型省下的那一步驗證相對價值變高（同樣接受率，節省的絕對時間更多），這正是投機解碼設計初衷所針對的場景：target 越昂貴，draft-then-verify 越划算。反過來說，在 4090 上跑 8B 這種「本來就很快」的 target，投機解碼的槓桿本來就小，某些任務甚至直接虧本。

創意寫作雖然仍未打平（0.82x），但已經比 8B Q4_K_M 的 0.65x 更接近打平，與 8B Q8_0 的 0.83x 相近——如果模型繼續放大（如 32B），推測會繼續往正的方向移動，但本次實驗未測更大模型，不宜外推過遠。

---

## 6. Draft 模型 vs Ngram 免 draft 模式

對應 `figures/05_draft_vs_ngram.png`。`ngram-mod` 是 llama.cpp 的 self-speculative 模式：不需要額外載入 draft 模型，改用雜湊表查找字面重複片段，猜測接下來的 token。這張雜湊表由整個 server 共用，先前請求處理過的內容也會命中（見 llama.cpp 該 commit 的 [`docs/speculative.md`](https://github.com/ggml-org/llama.cpp/blob/e3546c7/docs/speculative.md)）。

| 任務 | draft-simple（Qwen3-0.6B） | ngram-mod（免 draft） | ngram 接受率 | draft-simple 接受率 |
|---|---|---|---|---|
| 程式碼補全 | 1.23x | **2.76x** | 76.3% | 94.7% |
| 英翻繁中 | 0.75x | **1.99x** | 72.9% | 44.4% |
| 繁中創意寫作 | 0.65x | **1.09x** | 61.9% | 31.9% |
| JSON 結構化抽取 | 1.28x | **2.81x** | 100.0% | 98.7% |

`ngram-mod` 的每條 prompt 都在同一個 server 上連續執行 3 次，上表與圖中的倍率是 3 次合起來的中位數。依執行次序分開看（`tier_e_ngram.jsonl` 的 `ngram-t0`，每格 16 條 prompt；括號內為相對 baseline 的倍率與提出的草稿 token 總數）：

| 任務 | 第 1 次 tok/s | 第 2 次 tok/s | 第 3 次 tok/s |
|---|---|---|---|
| 程式碼補全 | 248.3（1.76x，1,216） | 574.2（4.06x，2,141） | 661.5（4.68x，2,136） |
| 英翻繁中 | 135.8（0.97x，0） | 330.7（2.35x，2,989） | 501.2（3.57x，3,281） |
| 繁中創意寫作 | 139.3（1.01x，0） | 153.7（1.11x，1,792） | 204.2（1.48x，2,688） |
| JSON 結構化抽取 | 140.8（0.99x，0） | 479.8（3.39x，1,404） | 481.2（3.40x，1,404） |

VRAM 成本差異同樣懸殊：`draft-simple` 需要額外載入 0.6B draft 模型 + 對應 KV cache，實測峰值 VRAM 從 baseline 的 ~8.0-8.1GB 增加到 ~9.4-9.5GB（+1.3~1.4GB）；`ngram-mod` 不載入任何額外模型，實測峰值 VRAM 仍在 ~8.0-8.2GB，與 baseline 幾乎無差異（在量測雜訊範圍內）。

**第一次執行時，`ngram-mod` 只有程式碼補全有加速**（1.76x，高於 `draft-simple` 的 1.23x；16 條 prompt 中有 10 條提出草稿）。JSON、翻譯與創意寫作都沒有提出任何草稿 token，速度與 baseline 相近（0.97–1.01x）：JSON 不如 `draft-simple` 的 1.28x，翻譯與創意寫作則只是沒有 `draft-simple` 的虧損。因此 2.81x、1.99x、1.09x 來自第 2、3 次重跑相同 prompt，不能當成第一次請求的加速。`ngram-mod` 幾乎不增加 VRAM 這點不變。（2026-12-22 更正：原文寫 `ngram-mod` 在全部四個任務都大幅贏過 `draft-simple`、是全場最大的發現，並且是唯一讓創意寫作翻正的設定。）

**誠實的方法論限制**：`ngram-mod` 的接受率機制與 draft 模型本質不同。Draft 模型是「學習式預測」——0.6B 模型真的在做語言建模、猜測下一個合理的 token；`ngram-mod` 則是「查表比對」——單純檢查接下來要生成的內容是否與雜湊表裡已出現過的字面片段重複。第一張表的接受率因此主要反映重跑相同 prompt：JSON 的 100% 是因為第 2、3 次的輸出與第 1 次完全相同（16 條 prompt 的 `content_sha256` 全部一致），翻譯的 72.9% 與創意寫作的 61.9% 也全部來自第 2、3 次；只有程式碼（縮排、變數名、樣板語法重複度高）在第 1 次就有草稿，當次接受率 74.1%（901/1,216）。**這代表 `ngram-mod` 的優勢出現在輸出會重複既有內容（prompt 本身，或 server 先前處理過的請求）的時候，不等同於 draft 模型的通用預測能力，不宜直接類推到所有場景**。後續量測（GitHub repo 的 `QWEN38_REPORT.md`）每輪都重啟 server、每條 prompt 只跑一次，同一個 8B 模型的 `ngram-mod` 在 JSON 上是 0.977x、0/0 提議，方向一致。本報告只驗證了這四類任務，建議實際部署前針對自己的任務類型，用不重複的 prompt 跑一次接受率抽測。（2026-12-22 更正：原文把 JSON 的 100% 歸因於輸出結構重複輸入 schema，把翻譯與創意寫作的接受率歸因於自然語言的自我重複。）

---

## 7. 兩引擎對比（llama.cpp vs LM Studio）

Baseline（無 draft）tok/s 中位數（temp=0）：

| 任務 | llama.cpp baseline | LM Studio baseline |
|---|---|---|
| 程式碼補全 | 141.3 | 123.1 |
| 繁中創意寫作 | 138.3 | 130.1 |
| JSON 結構化抽取 | 141.6 | 136.3 |
| 英翻繁中 | 140.6 | 123.2 |

Draft 開啟後絕對 tok/s（各自引擎預設 draft 參數）：

| 任務 | llama.cpp draft（n_max=3 預設） | LM Studio draft（n_max=16 預設） |
|---|---|---|
| 程式碼補全 | 173.4 | 222.1 |
| 繁中創意寫作 | 88.9 | 86.7 |
| JSON 結構化抽取 | 181.9 | 218.5 |
| 英翻繁中 | 105.3 | 96.7 |

LM Studio 的 baseline tok/s 反而比 llama.cpp 低（123-136 vs 138-142），但正優化任務開 draft 後絕對速度又反超 llama.cpp（程式碼 222.1 vs 173.4）。**這兩個現象不宜解讀成「LM Studio 引擎本質更快或更慢」**，因為至少有三個未對齊的變因同時存在：

1. **Flash Attention 預設不同**：LM Studio 載入面板預設開啟 FA；llama.cpp 這次全程未加 `-fa`（預設關閉）。
2. **draft 長度預設不同**：LM Studio `n_max=16`（`p_min=0.75`）遠比 llama.cpp `n_max=3`（`p_min=0.00`）激進，第 2、4 節已說明這對接受率與加速倍率的意義完全不同，兩邊「引擎預設值」比較本質上是在比較「兩組不同的 draft 策略」，不是單純的引擎效能對決。
3. **TTFT 量測基準不同**：llama.cpp 用 client 端 streaming 首個內容 chunk 的牆鐘時間，LM Studio 用非 streaming 回應中 server 自報的 `time_to_first_token`，本報告未對兩者做精確到毫秒級的跨引擎比較。

本報告的結論僅止於「兩引擎在同樣任務方向性上一致（程式碼/JSON 正優化、創意寫作/翻譯負優化）」，不對兩引擎的絕對效能高低下判斷。

---

## 8. 無損性驗證結果

對應 `figures/06_losslessness.png`。原始「temp=0 exact-match」若把「同一 config 重複呼叫」和「跨 config 比較（base vs draft）」混著算會得到誤導的數字，本報告拆成兩個獨立指標。

**Rep 內部一致性**（同一 config 重複呼叫 3-5 次，是否逐位元相同——這是量測 GPU/build 本身雜訊的基準線，理論上應該是 100%，因為根本沒換設定）：

| 引擎 / 模式 | Rep 內部一致性 |
|---|---|
| llama.cpp（Tier A/B/C/D/F 全部 config，含 base 與 draft、Q4/Q8、8B/14B、Qwen/Llama、n_max=2/4/8/16） | **100%** |
| llama.cpp `ngram-mod`（Tier E） | **48.4%**（例外） |
| LM Studio（base-t0 與 draft-t0 皆同） | **~54%** |

llama.cpp 除了 `ngram-mod` 之外全部 100%，代表這台機器上 llama.cpp 單一 request 的解碼路徑是完全可重現的。`ngram-mod` 只有 48.4% 是它自己的特性（推測跟雜湊查找快取狀態或動態比對長度有關），不是投機解碼通論。LM Studio 連完全沒開 draft 的 baseline 都只有 ~54%，代表 LM Studio 包在 llama.cpp 2.24.0 外面那層（parallel slot 架構、排程）本身就引入了額外的 non-determinism，這是 LM Studio 特有的工程特性，不是 llama.cpp 本身的問題。

**跨 config 一致性**（拿掉 rep 雜訊、比較同一任務在 base vs draft 下的代表輸出是否逐位元相同）：

| 比較組 | 跨 config 一致性 |
|---|---|
| llama.cpp Tier A / C / D / F（base vs draft，橫跨 Q4/Q8/8B/14B/Qwen/Llama） | **53-55%** |
| llama.cpp Tier B（n_max=2/4/8/16 四向比較，更嚴格） | **40%** |
| LM Studio Tier A（base vs draft） | 56.3%（**已混雜自身 rep 雜訊 ~54%，無法乾淨歸因於「開不開 draft」**） |

因為 llama.cpp 的 rep 雜訊是 0%，Tier A/C/D/F 這個 53-55% 是乾淨歸因：開 draft 後大約有一半機率會讓某個 token 位置翻轉、之後全部改道。原因是 batched 驗證（一次 forward 多個候選位置）跟單 token 逐步解碼在 GPU 上的浮點數加總順序不同（non-associative），當某位置 top-1/top-2 logit 極度接近時就可能翻轉 argmax——這是 GPU 推論常見的「batch invariance」問題，不是 speculative decoding 特有的缺陷。（另外，Tier E 因為只有 `ngram-mod` 單一 config、沒有另一個可比對的 draft-off 版本落在同一批次資料裡，其跨 config 欄位屬於平凡的自我比對，未列入此表，不具參考意義。）

**核心結論**：理論上的無損性——投機解碼的輸出分佈與不開 draft 時相同——這件事本身依然成立（Leviathan/Chen 的證明沒有被推翻）；但「逐位元可重現」不受保證，這是兩個不同層次的宣稱。如果你的應用需要 temp=0 時每次重跑都得到完全相同的輸出，開 draft 之後大約有一半機率某次重跑會走上不同的 token 路徑，這點需要在部署前明確評估是否可接受。

---

## 9. 結論：什麼任務值得開投機解碼

根據以上實測，在 RTX 4090 + Qwen3/Llama-3.1 8B 級別 target 的場景下：

1. **確定性/結構化任務（程式碼補全、JSON 抽取）幾乎必開**——除 n_max=2（temp=0 時程式碼與 JSON 都是 0.98x）外，所有測過的引擎、n_max、模型大小組合都是正優化。`ngram-mod` 在第一次執行時只對程式碼有效（1.76x），2.8x 左右的數字含重跑相同 prompt（第 6 節）。（2026-12-22 更正：原文寫所有組合都是正優化，且 `ngram-mod` 能推到 2.8x 左右。）
2. **程式碼補全，或會重複送出相同 prompt 的情境，可以優先試 `ngram-mod`**——零額外 VRAM 成本；但第一次執行時 JSON 沒有加速（0.99x，`draft-simple` 為 1.28x），翻譯與創意寫作也只與 baseline 持平（0.97x／1.01x）。務必先用自己的實際任務、不重複的 prompt 跑一次接受率抽測，不要假設它對「低重複結構」的任務同樣有效。（2026-12-22 更正：原文建議有 `ngram-mod` 就優先選它，理由是四個任務全贏 `draft-simple`；第 3、4、6 點的 `ngram-mod` 敘述一併更正。）
3. **開放式創意寫作用傳統 draft 模型幾乎必關**——本報告測過的所有組態（4 個引擎/tier、4 種 n_max、2 種 target 大小）沒有一次打平；`ngram-mod` 第一次執行時也只與 baseline 持平（1.01x），1.09x 含重跑相同 prompt。
4. **翻譯任務視 target 大小而定**：8B target 上是負優化（0.75x），但換成 14B target 就翻正（1.05x）——如果本來就打算用較大的 target 模型，翻譯值得開;如果堅持用小 target，建議關閉（`ngram-mod` 的 1.99x 含重跑相同 prompt，第一次執行為 0.97x）。
5. **Target 模型越大越值得開 draft**——8B→14B 全部四個任務加速倍率都上升，這是驗證投機解碼設計初衷最乾淨的證據：target 越貴，draft-then-verify 的槓桿越大。若你的 target 本來就很慢（更大模型、更長 context、CPU offload 等），投機解碼的期望值會比本報告 8B 組的數字更好。
6. **draft 長度（n_max）不要無腦調大或調小**：太短（n_max=2）連程式碼/JSON 都會虧；太長則開放式任務接受率崩得比加速快、部分結構化任務（程式碼）在 n_max=16 也開始回吐。若只能設一個固定值跑混合任務，n_max=4 附近是相對安全的折衷；有能力依任務分開設定則優先分開設（JSON 可以開更大、開放式任務直接關）。
7. **只有 temp=0 需要逐位元可重現時才需要在意無損性風險**——理論分佈不變仍成立，但實測顯示開 draft 後約有一半機率某次重跑會出現不同的 token 分岔（llama.cpp 跨 config 一致性 53-55%）；LM Studio 額外自帶更高的重跑雜訊（~54%），對可重現性要求高的場景應優先選 llama.cpp 且自行評估是否可接受這個機率。

---

## 附錄：其他方法論限制（摘自 PLAN.md，供覆核用）

- llama.cpp per-request 覆寫 `speculative.n_max/n_min/p_min` 的旗標實測無效（原始碼該段被 `#if 0` 停用），Tier B 每個 n_max 值都是重啟 server 量測，非同一進程內動態切換。
- `--spec-draft-n-max` 崩潰邊界不是乾淨的靜態門檻，具間歇性；本報告 Tier B 數據已套用寬鬆 `--parallel` workaround 後重跑，Tier A/C/D/F 沿用引擎預設 `--parallel=4`，兩者速度是否完全可比未做直接 A/B 驗證。
- LM Studio 統計來自非 streaming `/api/v0/chat/completions`，TTFT 量測路徑與 llama.cpp（client 端 streaming 首 chunk）不同，不宜做毫秒級跨引擎比較。
- LM Studio 與 llama.cpp 的 Flash Attention 開關狀態不同（LM Studio 預設開、llama.cpp 本次未開），兩引擎絕對 tok/s 差異可能部分來自此設定而非引擎本質差異。
- 全部 sampling 條件、prompt 集、模型雜湊與版本資訊詳見 [HF dataset 的 `docs/PLAN.md`](https://huggingface.co/datasets/steven0226/speculative-decoding-bench-rtx4090/blob/main/docs/PLAN.md)、`configs/` 與 `docs/model-hashes.txt`。
