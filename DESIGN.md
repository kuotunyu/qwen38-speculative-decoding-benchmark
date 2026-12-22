# DESIGN.md — 投機解碼原理與本專案的設計決策

> 本檔說明「投機解碼為什麼有效、為什麼無損、什麼前提下才能用」，並在每個理論小節後接上本專案（`PLAN.md` / `EVAL_REPORT.md`）的實測驗證或落差。目的是面試前重讀用，數字一律取自 `results/aggregated/*.csv` 已聚合進 `EVAL_REPORT.md` 的版本，或 `PLAN.md` 記錄的查證結論，不另外估算。`PLAN.md` 收在 [HF dataset 的 `docs/PLAN.md`](https://huggingface.co/datasets/steven0226/speculative-decoding-bench-rtx4090/blob/main/docs/PLAN.md)，本 repo 未收錄。
>
> 操作型名詞（Draft/Target 模型、接受率、n_max、tok/s、Tier A-F 等）沿用
> [README.md](README.md) 與 [EVAL_REPORT.md](EVAL_REPORT.md) 的定義；以下只列
> 本檔特有的**理論/數學向**名詞——讀第 2、4 節卡住符號或機制時查這裡。

## 名詞對照表（本檔專用）

### 分佈與採樣

| 名詞 | 白話解釋 |
|---|---|
| **分佈**（distribution）、記號 `p(x)` / `q(x)` | 「模型認為接下來這個字是 x 的機率有多高」。`p` 通常代表 target 的分佈、`q` 代表 draft 的分佈——兩者對同一個位置給出的機率不會完全一樣，這正是投機解碼要處理的落差 |
| **採樣**（sampling） | 從一個機率分佈裡「抽」出一個實際的 token，不是直接選機率最高的那個（那叫 greedy） |
| **Argmax / Greedy decoding** | 不抽籤，直接選機率最高的那個 token——決定性、可重現。等同 `temperature=0` |
| **拒絕採樣**（rejection sampling） | Leviathan/Chen 論文的核心技巧：draft 先抽一個候選，用某個機率決定「接受」或「拒絕」；拒絕的話**不是重抽一次 q**，而是從一個特別構造出來的「殘差分佈」重抽，這樣才能保證最終結果的統計性質跟直接用 target 抽一模一樣 |
| **殘差分佈**（residual distribution）、`norm(max(0, p−q))` | 白話：「target 想要的，扣掉 draft 已經幫你抽走的部分，剩下的重新標準化」。只有在 draft 提議被拒絕時才需要用到這個分佈重新抽一次 token |
| **接受機率 `min(1, p(x)/q(x))`** | Leviathan 論文決定「要不要接受 draft 這次提議」的公式：如果 target 也覺得這個字機率很高（p 大）、draft 沒有言過其實（q 沒有比 p 大太多），就照單全收；反之則按這個比值的機率決定接受與否 |
| **Exact-match 驗證**（本專案 llama.cpp 實際採用的方式） | 不用上面那套機率公式，而是「target 自己完整跑一次採樣，抽出一個 token，直接跟 draft 的提議比對是否**逐字相同**」——相同才接受，這是簡化版，見第 2.2 節 |

### 加速公式的符號（第 4 節）

| 符號 | 唸法/意思 | 對應本專案的什麼 |
|---|---|---|
| **α**（alpha） | 接受率，每個 draft 位置被接受的機率 | 本專案量到的 `draft_n_accepted / draft_n` |
| **γ**（gamma） | 每輪 draft 一次提議幾個候選 token | `--spec-draft-n-max`，Tier B 的掃描軸（2/4/8/16） |
| **c** | draft 模型一步前向的成本，相對 target 一步前向的成本比（例如 0.075 代表 draft 只要 target 7.5% 的算力） | 本專案僅用參數量比例粗估，未獨立量測 |

### 模型與驗證機制

| 名詞 | 白話解釋 |
|---|---|
| **前向傳播**（forward pass） | 模型「算一次」——把輸入丟進神經網路、一路往前算到輸出。Decode 階段每生成一個 token 通常對應一次前向傳播（investigating batched 情況見下） |
| **Batched forward**（批次前向） | 一次前向傳播裡同時處理多個 token 位置（不是一個一個算），這是投機解碼加速的核心——target 一次驗證 γ+1 個候選位置，跟分開跑 γ+1 次相比省下大量重複開銷 |
| **Sampler chain（採樣鏈）** | 決定「怎麼從機率分佈選出一個 token」的一整串規則，依序套用 temperature、top-k、top-p、min-p、重複懲罰（penalties）、文法限制（grammar）等——llama.cpp 的 exact-match 驗證要求 draft 提議跟「target 走完整條 sampler chain 後採到的結果」逐字相同，不是只比對原始機率 |
| **Vocab type / BOS / EOS token** | Vocab type：分詞演算法的種類（如 BPE）；BOS/EOS：一段文字「開始」與「結束」的特殊標記 token。這些是 llama.cpp 檢查 draft/target 是否可以配對的項目之一（見第 3.2 節） |
| **蒸餾對齊**（distillation-aligned） | Draft 模型如果是「從 target 蒸餾訓練出來的小模型」，兩者的機率分佈天生比較接近，接受率上限比隨便找一個小模型高。本專案用同家族模型（Qwen3-0.6B 配 Qwen3-8B）是類似邏輯的替代方案，雖非正式蒸餾但同源訓練，分佈重疊度有保障 |
| **Self-speculative decoding**（自我投機解碼） | 廣義類別：draft 來源不是另一個獨立模型，而是「利用自己已生成/已看過的內容」。本專案的 `ngram-mod`（第 6 節）就屬於這類 |

### 無損性驗證的兩層指標（第 2.3 節）

| 名詞 | 白話解釋 |
|---|---|
| **Rep 內部一致性** | 同一個設定（config）重複呼叫 3-5 次，是否每次都得到逐位元相同的輸出——量的是「這台機器/引擎本身的雜訊基準線」，理論上該是 100%（根本沒換設定） |
| **跨 config 一致性** | 拿掉上面那層雜訊後，比較「開 draft」跟「不開 draft」兩種設定的代表輸出是否逐位元相同——量的才是「投機解碼這個動作本身有沒有引入分岔」 |
| **Non-associative float ops（浮點數加總非結合律）** | 數學上 `(a+b)+c` 應該等於 `a+(b+c)`，但電腦浮點數運算因為捨入誤差，兩種加總順序可能得到極輕微不同的結果。GPU 批次運算時，「一次算 1 個 token」跟「一次算多個 token」內部加總順序不同，就可能觸發這個誤差 |
| **Batch invariance（批次不變性）問題** | 上述浮點誤差被放大成看得見結果的情況：當某個 token 位置的 top-1 和 top-2 候選機率極度接近時，batch 形狀改變帶來的微小數值差異就足以讓「選誰」的答案翻轉——這是 GPU 推論的通用現象，不是投機解碼專屬的缺陷 |

---

## 1. Draft-then-verify 原理

投機解碼（speculative decoding）用兩個模型合作解碼一段文字：

1. **Draft**（本專案固定用 Qwen3-0.6B / Llama-3.2-1B）以一般的自回歸方式，逐 token 快速生成 γ 個候選 token（`--spec-draft-n-max`，本專案的掃描軸，見第 4 節），生成過程完全不管 target 怎麼想。
2. **Target**（Qwen3-8B/14B、Llama-3.1-8B）把「已確定的上文 + draft 剛生成的 γ 個候選 token」一次性 forward，同時算出這 γ+1 個位置各自的下一個 token 分佈。
3. 從第一個候選位置開始，逐一比對「target 在該位置實際採到的 token」是否等於「draft 當初提議的 token」：相同就接受、繼續看下一個位置；一旦不同，就在該處停止，並且該位置直接採用 **target 剛剛採到的那個 token**（而非 draft 的提議）。這個 token 之後 draft 提議的其餘候選全部捨棄。

這個機制能加速的關鍵不在「兩個模型平行跑」（同一張 GPU 上 draft 與 target 其實是交替序列執行，見 `PLAN.md` 查證：Vulkan 後端上兩者甚至會完全序列化），而在於：**target 對 γ+1 個位置做一次 batched forward，在記憶體頻寬受限的 decode 階段，成本遠低於「跑 γ+1 次各自獨立的單 token forward」**。Draft-then-verify 用一次較貴的批次 forward，換來「平均每個 target 前向步驟可以吐出 1 個以上的 token」，只要 draft 便宜、猜中率不太差，就有淨賺。

---

## 2. 為什麼輸出分佈不變（無損）

「無損」這件事要分兩層講：一層是數學證明保證了什麼，一層是 llama.cpp 實際怎麼實作、以及本專案實測到的落差。

### 2.1 理論層：Leviathan et al. 與 Chen et al. 的證明要點

- **Leviathan, Kalman, Matias（arXiv 2211.17192，ICML 2023 oral）**——首次提出 speculative sampling：draft 從分佈 q 提議 token x，以接受機率 `min(1, p(x)/q(x))`（p 為 target 分佈）決定是否接受；一旦拒絕，改從殘差分佈 `norm(max(0, p−q))` 重新採樣。論文證明：不管接受或拒絕重採樣，最終輸出 token 的邊際分佈嚴格等於「單獨用 target 採樣」，也就是數學上完全無損，不是近似。
- **Chen et al.（DeepMind，arXiv 2302.01318）**——獨立提出 modified rejection sampling，證明在硬體數值精度範圍內同樣保持 target 分佈；在 Chinchilla 70B 分散式場景驗證約 2-2.5x。
- 兩篇證明的對象都是「輸出分佈」，不是「同一組隨機數種子下逐位元輸出相同」——理論從頭到尾就沒有承諾過 bit-for-bit 可重現，只承諾了統計分佈不變。這個區分是第 2.3 節的關鍵。

### 2.2 llama.cpp 實際實作的變體：exact-match 比對，不是機率性拒絕採樣

llama.cpp **沒有**實作 Leviathan 式的 `min(1, p/q)` 機率接受 + 殘差重採樣。實際邏輯在 `common/sampling.cpp` 的 `common_sampler_sample_and_accept_n()`：對每個 draft 位置，用使用者完整的 sampler chain（temperature、top-k/top-p、min-p、penalties、grammar…）在 target 的 logits 上**真的採樣一次**，得到一個 token，然後跟 draft 提議的 token 做**精確比對**——相等才繼續，不等就停止，且該位置輸出的就是 target 剛剛採樣出的那個 token（不是 draft 的猜測，也不是重新走一次殘差分佈）。

這個變體仍然無損，理由很直接：最終序列裡每一個 token 都是 target 自己的 sampler 真實採出來的結果，draft 只決定「這些採樣要不要一次批次做完再確認」，不改變採樣本身在抽什麼。代價落在效率而非正確性上：因為接受條件是「跟 target 這次實際抽到的 token 完全相同」而非機率比值，**接受率對 temperature 更敏感**——

- `temperature=0`（近似 greedy）時 target 是確定性 argmax，接受與否只看 draft 有沒有猜中 target 的 top-1，這是接受率的上限情境；
- `temperature>0` 時 target 每一步是從加溫後分佈隨機抽樣，即使 draft 猜中「機率最高的那個 token」，target 仍可能抽到別的候選，接受條件變成兩條鏈剛好抽出同一個 token 的機率，任務熵越高（創意寫作）掉得越兇。

llama.cpp 官方 PR #10455 討論串裡維護者也明言「speculative works best with greedy sampling」。本專案的 Tier A 數字方向與此一致：llama.cpp 程式碼任務 1.23x（temp=0）→ 1.20x（temp=0.8），創意寫作 0.65x（temp=0）→ 0.59x（temp=0.8），四個任務全部隨 temperature 升高而加速倍率下滑（`EVAL_REPORT.md` 第 1 節）。

### 2.3 實測驗證的落差：理論無損 ≠ 逐位元可重現

`PLAN.md`「Phase 3：無損性精確量化結果」把「同一 config 重複呼叫是否逐位元相同」與「跨 config（base vs draft）比較是否逐位元相同」拆成兩個獨立指標，結果非常乾淨：

**Rep-to-rep 決定性**（同一 config 重複呼叫 3-5 次）：

| 引擎 / 模式 | 結果 |
|---|---|
| llama.cpp（Tier A/B/C/D/F 全部 config，含完全沒開 draft 的 base-t0） | **100%** |
| llama.cpp `ngram-mod`（Tier E，例外） | 48.4% |
| LM Studio（base-t0 與 draft-t0 皆同） | ~54% |

**跨 config 一致性**（拿掉 rep 雜訊，比較同任務 base vs draft 的代表輸出）：

| 比較組 | 結果 |
|---|---|
| llama.cpp Tier A/C/D/F（橫跨 Q4/Q8、8B/14B、Qwen/Llama） | **53-55%** |
| llama.cpp Tier B（n_max 2/4/8/16 四向比較） | 40% |
| LM Studio Tier A（base vs draft，已混雜自身 ~54% rep 雜訊） | 56.3%（無法乾淨歸因） |

因為 llama.cpp 自己的 rep 雜訊是 0%，53-55% 這個數字是**乾淨歸因**：開 draft 之後，大約有一半機率會讓輸出在某個 token 位置翻掉、之後全部改道，這不是 config 抖動雜訊,而是「開/關 draft」這個動作本身造成的分岔。原因是 batched 驗證（一次 forward 算多個候選位置）與逐 token 解碼在 GPU 上的浮點數加總順序不同（non-associative float ops），當某位置 top-1/top-2 logit 極度接近時，不同的 reduction 順序就可能翻轉 argmax 結果——這是 GPU 推論常見的「batch invariance」問題，**不是投機解碼特有的缺陷**，換句話說即使不接 draft 模型，任何會改變 batch 形狀的操作（例如改變 `--parallel`、改變 batch size）理論上都可能觸發同樣現象。

**這裡的兩層宣稱要分開講清楚，不能只講好聽的一半**：
- 「理論無損」＝輸出**分佈**不變——Leviathan/Chen 的證明依然成立，本專案沒有、也不可能推翻它。
- 「逐位元可重現」是一個**不同層次**的經驗性質，理論從未保證它，本專案實測顯示它在 llama.cpp 上大約只有 53-55%（temp=0）。

如果應用場景需要「temp=0 每次重跑都拿到完全相同的輸出」，開 draft 之後大約有一半機率某次重跑會走上不同的 token 路徑——這是需要在部署前明確評估、而非能被理論證明消除的風險。LM Studio 因為自身的 slot/排程層另外引入了額外 non-determinism（連 baseline 都只有 ~54% rep 一致性），這個風險在 LM Studio 上更難單獨歸因給投機解碼。

---

## 3. Tokenizer 一致性為何是硬性前提

### 3.1 機制原因

第 1 節的驗證步驟是「比對 draft 提議的 token ID 是否等於 target 實際採到的 token ID」——這個比較只有在**兩個模型共用同一份詞表（同一個 ID ↔ 同一個字串）**時才有意義。如果 draft 與 target 的 vocab 不同，同一個整數 ID 在兩邊代表不同的文字片段，比對就變成拿蘋果比橘子：即使 ID 恰好相等也毫無意義（純屬巧合），即使 draft「猜對了語意」也幾乎不可能在 ID 層級被判定為接受。這不是效能問題，是正確性問題——驗證機制本身會失效。

### 3.2 llama.cpp 原始碼的實際檢查邏輯

`common/speculative.cpp` 的 `common_speculative_are_compatible()` 在啟動時做「近似相等」而非嚴格相等的檢查（來源：master 原始碼，2026-07-13 查證）：

1. **vocab type 必須相同**，否則直接報錯拒絕啟動（log：「draft model vocab type must match target model」）。
2. **BOS / EOS token 必須相同**（分別報錯：「draft model bos tokens must match target model」「draft model eos tokens must match target model」）。
3. **vocab 大小差距上限**：`SPEC_VOCAB_MAX_SIZE_DIFFERENCE = 128`，超過就報「target vocab size %d does not match draft vocab size %d」拒絕。
4. **逐一比對特殊 token 之後的一般 token 文字內容**：從 `SPEC_VOCAB_CHECK_START_TOKEN_ID = 5` 開始逐一比對 draft 與 target 的 token 文字是否相同，不同就報「token %d content differs」拒絕；也就是說**只有前 5 個特殊 token 被排除在逐字比對之外**，其餘 vocab 內容必須完全一致。

換句話說：允許 vocab 大小差異在 128 以內、前 5 個特殊 token 不比對，但除此之外每一個 token 的文字內容都必須逐字相同。這比「同一個模型家族」更嚴格——不是「差不多的 tokenizer 就行」，而是幾乎要求同一份詞表檔案。

### 3.3 本專案的實際驗證證據

兩組 target/draft 配對都在下載前先做過 tokenizer 一致性查證（`PLAN.md` 查證結論 #4、#5），符合上述硬性要求：

**Qwen3-8B / Qwen3-14B（target）× Qwen3-0.6B（draft）**：直接比對兩邊 `config.json`，`vocab_size=151936`、`bos_token_id=151643`、`eos_token_id=151645` 完全相同，architecture 同為 `Qwen3ForCausalLM`，滿足硬性前提。（作為對照：Qwen3.5/3.6 換了新 tokenizer，vocab 擴到 248,320，與 Qwen3 的 151,936 完全不相容——這正是本專案「排除 Qwen3.5/3.6、用 Qwen3」的直接理由，見 `PLAN.md` 查證結論 #4。）

**Llama-3.1-8B-Instruct（target）× Llama-3.2-1B-Instruct（draft）**：不只比對 `config.json`（`vocab_size=128256`、`bos_token_id=128000`、eos token `<|eot_id|>`=128009 兩邊相同），更進一步直接對兩邊 `tokenizer.json` 檔案（17.2MB）算 **SHA256**，結果完全一致：

```
6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b
```

這是比 llama.cpp 內建檢查更強的證據——不只是「vocab size 與特殊 token 相同」，而是整份 tokenizer 定義檔位元級相同。（此 SHA256 是 tokenizer 定義檔的雜湊，用來驗證兩個模型共用同一份詞表；`docs/model-hashes.txt` 記錄的是本專案實際下載的 GGUF **模型權重檔**整檔 SHA256，屬於檔案完整性驗證，兩者是不同用途、不要混淆。）

作為反例參考，`methodology.json` 查證整理的社群實測顯示：跨家族配對（例如 Qwen draft 配 Llama target）即使勉強跑起來，接受率也會崩到 10-20%——這還是在 tokenizer 差異被某種橋接機制處理過的情況下；本專案兩組配對都嚴格同家族同詞表，不涉及跨 tokenizer 橋接。

---

## 4. 加速公式：為什麼 draft 長度不是越長越好

Leviathan/Chen 給出的期望加速比公式：

```
speedup = (1 − α^(γ+1)) / ((1 − α)(γc + 1))
```

- **α**：每個 draft 位置被接受的機率（理論推導假設為固定常數、各位置獨立同分布）
- **γ**：每輪 draft 的候選 token 數（對應 `--spec-draft-n-max`，本專案 Tier B 的掃描軸）
- **c**：draft 模型一步前向相對於 target 模型一步前向的成本比

直覺：分子是「每輪平均能省下多少 target 前向步驟」，隨 γ 增加而趨近 1（α<1 時邊際貢獻遞減）；分母是「每輪要付出的總成本」（1 次 target 驗證的固定成本 + γ 次 draft 前向、每次成本 c），隨 γ **線性**增加。所以加速比是一條先升後降（或至少趨緩）的曲線：γ 太小浪費了「一次 forward 驗證多個位置幾乎不加價」的優勢，γ 太大則分母吃掉分子的邊際收益，尤其當 α 本身不高時，這條曲線見頂得更早。

**本專案 Tier B 的實測現象完全對上這個直覺，甚至比公式描述的更極端**（`EVAL_REPORT.md` 第 4 節，llama.cpp，temp=0）：

| n_max | 程式碼 tok/s（接受率） | 英翻繁中 tok/s（接受率） |
|---|---|---|
| 2 | 138.2（89.1%） | 101.1（53.9%） |
| 4 | 177.5（81.9%） | 102.6（39.0%） |
| 8 | 196.9（73.0%，見頂） | 73.4（22.3%） |
| 16 | 189.5（55.1%，略降） | 51.7（11.5%，持續探底） |

baseline（無 draft）：程式碼 141.3 tok/s、翻譯 140.6 tok/s。

程式碼任務的速度在 n_max=8 見頂（1.39x）、n_max=16 反而略降（1.34x）——與公式預測的「先升後趨緩甚至下降」形狀一致；翻譯任務則是任何 n_max 都打不平，且在 n_max=4 略升（101.1 → 102.6 tok/s）後就隨 n_max 增加**變慢**，因為它的接受率基底本來就低，公式裡分子的邊際貢獻早早就被分母的線性成本追過。

**一個公式沒有明講、但實測看得很清楚的落差**：公式把 α 當成不隨 γ 變動的常數，但本專案量到的「accepted/generated」比例在四個任務上都隨 n_max 增加**單調下滑**——程式碼從 89.1%（n_max=2）掉到 55.1%（n_max=16），翻譯從 53.9% 掉到 11.5%，創意寫作與 JSON 也是同樣方向（`EVAL_REPORT.md` 第 4 節）。這代表接受率不是「draft/target 這對模型的固定屬性」，而是會跟你要求 draft 起草多長掛勾。一個合理的推測性解釋（**未在本專案中直接驗證因果機制，僅為對現象的推論**）：draft 鏈中越後面的位置，是建立在 draft 自己前面已經生成、而非 target 真正會產生的上文之上，鏈越長，這段「自我延伸」的上文與 target 實際會走的路徑偏離越多，預測難度沿著鏈逐步複合放大。這也解釋了為什麼實測曲線比公式（假設固定 α）預期的更早見頂、下降得更快。

至於成本比 c：Qwen3-0.6B 相對 Qwen3-8B 的參數量比約 0.6/8 ≈ 0.075，可以當作 c 的粗略量級估計（decode 階段成本大致隨啟用參數量縮放是一個常見近似）——**本專案並未獨立量測 draft 模型單獨解碼的 tok/s 去校準 c 的精確值**，這裡只提供公式參數的直覺對應，不作為本專案量測到的數字。

---

## 5. draft 模型固定用 Q8_0 的理由

`PLAN.md` 模型清單將 draft 模型（Qwen3-0.6B、Llama-3.2-1B）固定為 Q8_0，不像 target 模型那樣拉開 Q4_K_M / Q8_0 兩檔比較（那是 Tier C 的量化軸）。理由是一個成本-風險的不對稱權衡：

1. **VRAM 省下的空間本來就有限**。Draft 模型本身只有 0.6B / 1B 參數，Q8_0 權重分別是 0.64GB / 1.32GB；即使進一步壓到更低位元，省下的也只是零點幾 GB 級別的差距。而本專案最吃 VRAM 的組合（8B Q8_0 target + draft + 8K KV）實測落在 12-13GB，14B 組約 13GB，24GB 的 4090 上都有 10GB 以上餘裕（`PLAN.md`「模型清單」小節）——VRAM 從來不是本專案要解決的瓶頸，進一步壓縮 draft 位元數換不到任何實質好處。
2. **量化對小模型的傷害通常比大模型明顯**。同樣的位元數壓縮，一個 0.6B/1B 級小模型的「每參數可承擔的表示容量」本來就緊繃，量化雜訊相對整體訊號的佔比更高，更容易讓輸出分佈偏離全精度版本；而 draft 模型的唯一工作是儘量逼近 target 會怎麼採樣——一旦 draft 本身因量化而失準，提議的 token 會更常常對不上 target 的實際採樣，直接反映成**接受率下降**，而接受率下降正是投機解碼加速的天敵（見第 4 節公式）。用一塊本來就不缺的 VRAM 去換一個會直接侵蝕實驗核心指標（加速比）的風險，划不來。
3. **控制變因的實驗設計考量**。固定 draft 精度也讓 Tier C（target 的 Q4_K_M vs Q8_0 對照）乾淨地只測「target 量化」這一個變因，不會被「draft 量化也同時在變」污染;同理 Tier B（n_max 掃描）、Tier D（8B vs 14B）等軸線的比較,都建立在「draft 端已固定」這個前提上,才能把觀察到的差異乾淨歸因給該軸自己的變數。

---

## 6. Ngram-mod：不是學習式 draft，是查表式自我投機解碼

`--spec-type ngram-mod` 是 llama.cpp 的另一種投機策略，機制與「draft 模型」完全不同：

- **draft-simple**（Qwen3-0.6B / Llama-3.2-1B）：draft 是一個真正在做語言建模的小模型，透過學到的參數，對「接下來最可能的 token」做出獨立預測，需要額外載入權重與 KV cache。
- **ngram-mod**：不載入任何額外模型，用雜湊表查找字面重複片段——如果接下來要生成的內容之前出現過相同的 n-gram，就直接把歷史上那段內容的後續字面內容拿來當候選（這張表由整個 server 共用，除了目前的 prompt 與已生成內容，先前請求處理過的內容也會命中，見 llama.cpp 該 commit 的 [`docs/speculative.md`](https://github.com/ggml-org/llama.cpp/blob/e3546c7/docs/speculative.md)）,本質是「自我投機」（self-speculative）：模型用自己已經產生或已經看過的文字作為 draft 來源，而不是另一個學習式的預測器。

因為不涉及另一個模型，**ngram-mod 的 VRAM 成本近乎零**：本專案實測 baseline VRAM 峰值約 8.0-8.2GB，開 ngram-mod 後仍在同一範圍內（在量測雜訊內），而 draft-simple 會把峰值從 ~8.0-8.1GB 推到 ~9.4-9.5GB（+1.3~1.4GB，`EVAL_REPORT.md` 第 6 節)。這個機制差異也表示 ngram-mod 的接受率取決於接下來的內容「是否已經出現過」，而不是任務的「語意可預測性」。Tier E 的每條 prompt 都在同一個 server 上連續執行 3 次：JSON 抽取的 100% 接受率全部來自第 2、3 次（輸出與第 1 次完全相同），第 1 次沒有提出任何草稿；程式碼（縮排/變數名/樣板語法重複度高）在第 1 次就有草稿，3 次合計為 76.3%。同任務下 draft-simple 的接受率分別是 98.7%、94.7%，兩者機制不同，不能直接比較意義。

`EVAL_REPORT.md` 第 6 節的比較如下。ngram-mod 欄是 3 次執行合起來的中位數，括號內是第 1 次執行：

| 任務 | draft-simple | ngram-mod |
|---|---|---|
| 程式碼補全 | 1.23x | **2.76x**（1.76x） |
| 英翻繁中 | 0.75x | **1.99x**（0.97x） |
| 繁中創意寫作 | 0.65x | **1.09x**（1.01x） |
| JSON 結構化抽取 | 1.28x | **2.81x**（0.99x） |

第 1 次執行時，ngram-mod 只有程式碼比 baseline 快；JSON 與 baseline 持平，不如 draft-simple 的 1.28x；翻譯與創意寫作也只與 baseline 持平（draft-simple 在這兩個任務上是負優化）。其餘加速來自重跑相同 prompt 時命中先前的內容，不是通用的預測能力提升，**不能當成第一次請求的加速，也不宜直接類推到低重複度、高原創性要求的任務**——部署前建議針對實際任務、用不重複的 prompt 跑一次接受率抽測，而非假設 ngram-mod 的優勢是普適的。（2026-12-22 更正：原文寫 ngram-mod 在全部四個任務都大幅贏過 draft-simple、是全場最大的發現，並且是唯一能讓創意寫作翻正的設定。）

---

## 參考來源

- Leviathan, Kalman, Matias. *Fast Inference from Transformers via Speculative Decoding.* arXiv:2211.17192（ICML 2023 oral）
- Chen et al. (DeepMind). *Accelerating Large Language Model Decoding with Speculative Sampling.* arXiv:2302.01318
- llama.cpp 原始碼（commit `e3546c7`，2026-07-11，本專案實際建置版本）：`common/sampling.cpp`（`common_sampler_sample_and_accept_n`）、`common/speculative.cpp`（`common_speculative_are_compatible`）、`docs/speculative.md`
- llama.cpp PR #10455（討論 greedy sampling 最適合投機解碼）
- 本專案 `PLAN.md`（查證結論、Phase 1-3 修正紀錄、無損性精確量化結果）、`EVAL_REPORT.md`（第 1、2、4、6、8 節）、`docs/model-hashes.txt`（GGUF 檔案完整性雜湊）
