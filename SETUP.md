# SETUP — 環境建置與復現步驟

本專案在 **Win11 + WSL2（Ubuntu）+ RTX 4090 24GB** 上執行：

- llama.cpp（llama-server）跑在 **WSL2 + CUDA**
- LM Studio 跑在 **Windows 原生**（Phase 2）
- benchmark runner（Python）跑在 **Windows 側**；TTFT 不可跨引擎比較（llama.cpp 由 client 端量測，LM Studio 只有 server 回報值）

## 1. 本次實驗的實際環境（結果復現時的參照）

| 項目 | 值 |
|---|---|
| GPU / 驅動 | RTX 4090 24GB / 591.86（Windows 驅動，WSL 共用） |
| WSL distro | Ubuntu-bench（WSL2） |
| llama.cpp | commit `e3546c7`（2026-07-11）、`GGML_CUDA=ON`、`CMAKE_CUDA_ARCHITECTURES=89` |
| llama-server 旗標快照 | [docs/llama-server-help-e3546c7.txt](docs/llama-server-help-e3546c7.txt) |
| CUDA toolkit（WSL） | 13.1（另裝 12.9） |
| Windows Python | 3.10 + httpx + PyYAML |
| LM Studio | Phase 2 記錄（app 版本 / llama.cpp runtime 版本 / Engine Protocol 狀態） |

## 2. WSL 側：llama.cpp CUDA 建置

前提：Windows 已裝 NVIDIA 驅動（WSL 內**不要**裝 Linux 驅動）；WSL 內 `nvidia-smi` 看得到卡。

```bash
# CUDA toolkit（WSL-Ubuntu 版，僅 toolkit 不含 driver）：見 NVIDIA 官方 CUDA on WSL 指南
sudo apt install build-essential cmake git

git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout e3546c7          # 本實驗使用的 commit（或自選最新 release）
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89   # 89 = Ada (4090)
cmake --build build --config Release -j $(nproc) --target llama-server
```

注意（2026-07 當下）：官方 release 的預編譯 CUDA binary **只有 Windows 版**，Linux/WSL 必須自編。

### 投機解碼關鍵旗標（2026 新介面）

2026-06 起 `-md` 不再自動啟用投機解碼，必須明確指定 `--spec-type`：

```bash
llama-server -m Qwen3-8B-Q4_K_M.gguf \
  --spec-type draft-simple -md Qwen3-0.6B-Q8_0.gguf --spec-draft-ngl 999 \
  -ngl 999 -c 8192 --host 127.0.0.1 --port 18080 \
  --chat-template-kwargs '{"enable_thinking":false}' --reasoning-budget 0   # Qwen3 關 thinking
```

- `--spec-draft-n-max`（預設 3）／`--spec-draft-n-min`（0）／`--spec-draft-p-min`（0.00）
- 以上三者只能用 server 啟動旗標設定；HTTP request body 的 `"speculative.n_max"` 等鍵在這個 build **不生效**（見下方說明），本專案掃描 draft 長度時每個值各重啟一次 server
- ngram 免 draft 模式：`--spec-type ngram-mod`（不需 `-md`）
- 接受率：response `timings.draft_n` / `timings.draft_n_accepted`；server log 亦印 `draft acceptance = ...`

### ⚠️ 已知 bug：`--spec-draft-n-max >= 8` 會讓 server 崩潰（e3546c7）

實測發現（非官方文件記載，Phase 1 smoke run 時排查出來）：draft 長度設到 8 以上，第一個請求就觸發

```
GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max) failed
```

根本原因：`common/speculative.cpp:2224`（`common_base_params_to_speculative`）把 **draft** context 的 `n_outputs_max` 寫死等於 `--parallel`（預設 4），完全沒有跟著 `--spec-draft-n-max` 一起放大，導致大 draft 長度所需的輸出 slot 數超出 draft context 配置的上限。二分搜尋確認：n_max ≤ 7 用預設 `--parallel 4` 穩定；n_max = 8 起必崩（`--parallel` 恰好等於 n_max 時偶爾仍不穩定，邊界公式未完全查清）。

**Workaround**：n_max ≥ 8 時額外加 `--parallel <n_max + 8>`（VRAM 增量 <100MB，因 `kv_unified=true` 不依 slot 數倍增；concurrency 仍固定 1，不影響量測結果）。已寫入 [scripts/engines/llamacpp.py](scripts/engines/llamacpp.py)，Tier B 掃描不需手動處理。

同時發現：per-request body 帶 `"speculative.n_max"` 等鍵**完全不生效**——`tools/server/server-schema.cpp:197` 這段解析邏輯被原始碼 `#if 0` 整段停用（註解：「to keep things simple, we disable speculative parameter adjustments for now」），儘管 README 範例仍列出這些欄位名。draft 長度只能靠 CLI 旗標 + 重啟 server 調整（本專案 runner 已按此設計：`configs/experiments/*.yaml` 的 `spec_n_max` 是 server 啟動參數，不同值各自觸發一次 server 重啟）。

## 3. 模型下載

```powershell
python scripts/download_models.py          # 全部
python scripts/download_models.py qwen3-8b-q4km qwen3-06b-q8   # Phase 1 兩顆
```

檔案落在 WSL 側 `~/models/specdec/`（路徑見 [configs/models.yaml](configs/models.yaml)）；SHA256 記錄於 `docs/model-hashes.txt`。LM Studio 用的 Windows 側拷貝以同 hash 驗證視為同一檔。

## Qwen3.8 extension：建置、下載與執行 gates

這一組 extension 不使用上方 legacy `llama.cpp` source/build/binary，也不使用
`~/models/specdec/`。它的固定引擎 tree 是
`/home/benchmark-user/llm-bench/llama.cpp-qwen38-b10588`，binary 是
`/home/benchmark-user/llm-bench/llama.cpp-qwen38-b10588/build/bin/llama-server`；模型唯一
final destination 是 `/home/benchmark-user/models/specdec-qwen38/Qwen3.8-27B-Q4_K_M.gguf`。

必須按下列 gate 順序前進；任何 gate 失敗都停止，修正後從該 gate 重跑，不能跳到量測。

1. Contract gate（零副作用）：

   ```powershell
   python scripts/download_qwen38.py --dry-run
   pwsh -NoProfile -File scripts/setup_qwen38_engine.ps1 -DryRun
   ```

   每個 command 僅輸出一個可解析的 JSON object。模型 JSON 固定指向
   `bartowski/Qwen3.8-27B-GGUF` revision
   `f0eec4a4bb4975114a030d048952d83c0a53c034`、`Qwen3.8-27B-Q4_K_M.gguf`、
   17,772,537,440 bytes 與 SHA256
   `e103abf9d914d1d7b2f2592f055f2759a71195c350a01c135f71aaae86bca52b`。

2. Driver gate：在 WSL 檢查 GPU 可見性。

   ```powershell
   wsl.exe -d Ubuntu-bench -e nvidia-smi
   ```

   `nvidia-smi` 顯示的 `CUDA Version` 是 **Windows NVIDIA driver 支援的 CUDA
   compatibility 上限**，不是已安裝的 WSL CUDA toolkit，也不能證明 `nvcc` 或 CUDA
   headers 可供 CMake 使用。

3. Toolkit gate：在相同 WSL distro 確認編譯工具實際存在。

   ```powershell
   wsl.exe -d Ubuntu-bench -e bash -lc 'command -v nvcc && nvcc --version && cmake --version && git --version'
   ```

   若 driver compatibility 足夠但 `nvcc` 不存在，安裝 WSL-Ubuntu CUDA **toolkit**（不要在
   WSL 安裝 Linux NVIDIA driver），然後重跑此 gate。

4. Engine gate：建立隔離、pinned 的 llama.cpp release build。

   ```powershell
   pwsh -NoProfile -File scripts/setup_qwen38_engine.ps1
   ```

   Script 只 clone 官方 `ggml-org/llama.cpp` 到獨立 source path，checkout `b10588` 後在
   build 前要求 `HEAD == 70adb1b4cea5ee39f867792c78dc59320921eda7`，並以 Release、
   `GGML_CUDA=ON`、`CMAKE_CUDA_ARCHITECTURES=89` 建置唯一的 `llama-server` target。

5. Model gate：下載可恢復的 pinned artifact。

   ```powershell
   python scripts/download_qwen38.py
   ```

   下載一律落在 `.part`，以 bytes 與 SHA256 驗證後才以 atomic rename 發佈 final file。若
   final 已存在，只有兩項驗證都完全相符才 skip；不相符時 script 直接 abort，絕不刪除或覆寫
   該 final。不要下載 Q5、FP8、BF16、mmproj 或額外 draft model。

6. Runtime/preflight gate：確認實際 build/model provenance 後，先執行
   `python scripts/run_extension.py --experiment configs/experiments/qwen38_smoke.yaml --preflight-only`。
   preflight 會在 pinned distro 中重新取得 source `HEAD`、engine `--version`，並對本次
   experiment 參照的 binary/model 各做一次 `stat` 與 SHA256；任一實體不存在或與
   runtime manifest 不符，都在構造 server 之前 fail closed。preflight 失敗不可
   啟動 server 或開始 smoke。

   Extension 的所有 WSL 呼叫都固定為 `Ubuntu-bench`；runner 只終止自己啟動且
   executable 路徑相符的 Linux PID，不會使用 distro-wide `pkill`。若 Windows 被強制重啟而
   留下孤兒，先以
   `wsl.exe -d Ubuntu-bench -e ps -eo pid=,args=` 查出明確 PID，再核對
   `/proc/<PID>/exe` 確實是上述 pinned binary 後，只對該 PID 發出 `kill -TERM`；
   不要用 `pkill llama-server`。

7. Smoke gate：依序跑 baseline、MTP（需非零 draft counters）、ngram 的 one-prompt smoke；任一
   request 失敗或輸出空／毀損即停止。只有全部 smoke gates 通過後才能執行
   `qwen38_core.yaml` 的完整矩陣。Runner 會先保留 lifecycle/request failure JSON，再以
   nonzero exit 結束；ngram 因內容而沒有 proposal 的合法 `0/0` 不會被誤判為
   runner failure，最終語意覆蓋仍以 formal completion analysis 為準。

## 4. Windows 側：runner

```powershell
uv sync --locked --extra analysis --extra dev
# 或只跑 benchmark：pip install httpx pyyaml
python scripts/run_bench.py --experiment configs/experiments/smoke.yaml
```

- Windows → WSL 連線走 WSL2 預設 localhostForwarding（`http://127.0.0.1:18080`）
- runner 會自動經 `wsl.exe` 啟停 llama-server、暖機 2 次、逐筆寫 `results/raw/*.jsonl`（斷點續跑：已完成 run 自動跳過）
- VRAM 峰值由 Windows 側 nvidia-smi 輪詢（WSL 內 nvidia-smi 記憶體查詢不完整，勿用）

## 5. 計時紀律

- 跑矩陣時 **GPU 獨占**：關閉其他 GPU 負載（遊戲、瀏覽器硬體加速、其他模型 server）
- 每組至少 5 次（掃描項 3 次）取中位數；`cache_prompt: false` 防 prompt cache 虛增
- LM Studio（Phase 2）：統計走 legacy `/api/v0/chat/completions`（`accepted_draft_tokens_count` 等欄位）；0.4.17+ 投機解碼為 load-time 設定且預設開啟，baseline 前先確認 draft 已關

## 6. 無損性的實務細節（temp=0 exact-match 並非保證 100%）

llama.cpp 的 speculative 驗證是「target 用完整 sampler 鏈實際採樣後跟 draft 逐 token 比對」，理論上保證輸出**分佈**與不開 draft 時相同。但 smoke run 實測發現：同一 prompt 在 base / n_max=3 / n_max=8 三種設定下，多數逐位元完全相同，但偶爾某個位置會分岔（例：`list(count.keys())` vs `list(set(items))`），推斷是 batched draft 驗證（一次 forward 處理多個位置）與逐 token 解碼在 GPU 上的浮點數 reduction 順序不同（batch-size-dependent numerical non-determinism），當某位置 top-1/top-2 logit 極接近時翻轉 argmax。這不是 bug，是「理論無損（分佈不變）」與「實務逐位元重現」的本質差異——Phase 2/3 的無損性驗證因此報告 **exact-match 比例**而非單一通過/失敗。
