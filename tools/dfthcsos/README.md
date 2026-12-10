# tools/dfthcsos：dfthcsos 提交的可重現 pipeline（issue #8）

一條指令，從官方輸入與 loader 電路產生完整的 dfthcsos 提交資料夾：

```bash
.venv/bin/python tools/dfthcsos/build.py --out out/dfthcsos          # 約 30 秒、1 GB
VERIFY_OUT=out/verify scripts/verify.sh dfthcsos out/dfthcsos         # 官方驗證
.venv/bin/python tools/dfthcsos/costs.py 9 127 45 7                   # 只算 T、Q
.venv/bin/python -m unittest tools/dfthcsos/test_costs.py             # 成本計算機的測試
```

`--loaders` 預設是公開的 ozertuu 資料集（`~/.datasets/vqcc-public/ozertuu-quantum-sim-linalg-cache/dfthcsos`）。
結果是決定性的：同樣的輸入每次產生同樣的檔案。

## 結果（2026-12-10，margin 1e-6、單執行緒，官方驗證預設 salt 與另一個 salt 都一樣）

| | 公開最佳（ozertuu） | 這個 pipeline |
|---|---:|---:|
| cost | 244,114,635.98 | **244,112,066.19**（−0.0011%） |
| lambda_eff | 46.8630218934 | 46.8625285690 |
| T、Q | 12,862、405 | 12,862、405 |
| error_1 距 0.020 Ha | 1.41e-6 | 1.00e-6 |
| error_2 距 0.020 Ha | 1.18e-6 | 1.00e-6 |
| E_gap 距 3.914898 Ha | 1.23e-6 | 1.00e-6 |
| Lambda 距 49 | 233.4 | 233.4 |

## 檔案

| 檔案 | 內容 |
|---|---|
| `build.py` | 主程式：讀 loader → 解碼向量 → refit 權重 → 官方函式複核餘量 → 寫出資料夾 |
| `costs.py` | 成本計算機：由 (R, B, C, brot, J) 與 loader 的 Toffoli、qubit 算 T、Q、cost（#9 掃形狀會用） |
| `model.py` | 權重 → error_1、error_2、Lambda、E_gap、lambda_eff 與梯度 |
| `fit.py` | refit：augmented Lagrangian，加上牛頓投影保證餘量 |
| `inputs.py` | 讀 loader（kickmix 模擬讀回 word）、Givens 樹、FCIDUMP 與固定位移 |

## 哪些是自己的、哪些是沿用的

| 部分 | 來源 |
|---|---|
| 15 個 loader 電路 `angle_k_*.kmb`（一趟 3,220 Toffoli） | 沿用公開的 ozertuu 資料集（scope 允許，自寫 loader 是 #11） |
| angle word（brot 7、J 5）與 Givens 樹 `tree_edges` | 沿用：word 寫死在 loader 裡，而 word 是在這棵樹上定義的，換樹就要換 loader |
| 向量 `U` | 自己算：模擬 loader 讀回 word，在樹上解碼 |
| 權重 `W`、`H2_I` | 自己的 refit（`fit.py`），起點是公開表格的權重 |
| `H1_I`、`Hsym_lower` | 官方固定位移檔（驗證程式本來就忽略提交的值） |
| 成本計算機 | 自己改寫官方 `SpinFreeData_V1`，測試逐一比對官方模組 |
| 讀檔、模擬、解碼、最後的指標 | 直接呼叫官方 `verifiers/dfthcsos/scoreinfra`，數字和官方驗證一致 |

## 數學重點（細節在 `model.py` 開頭）

- loader 固定後，向量就固定，能動的只剩 w（R×B×C）與 w_B（R×C）。
- 每一欄 (r, c) 可以整欄變號，所以取 w ≥ 0、w_B = -h ≤ 0。這時
  `lambda_eff^2 = E_gap * (2 * pos - const)`，pos 是 h1' 正特徵值的總和。
- 最佳點上 error_1、error_2、E_gap 三道門檻都貼住，所以 refit 是帶三個限制的最佳化；
  最後一步把三個值精確落在「門檻 - margin」（預設 margin 1e-6，和公開解相同；Kaggle 是 x86、BLAS 不同，餘量太小可能在 Kaggle 上 FAIL）。

## 試過但沒放進來：不用公開權重、從亂數開始

向量固定時，error_2 只和 w 有關。只擬合 error_2 能到多低（L-BFGS-B，w ≥ 0）：

| 起點 | error_2 谷底 |
|---|---:|
| 公開權重 | 0.01969 |
| 亂數，直接 45 欄（三個種子） | 0.0202 ～ 0.0208 |
| 亂數，先 70 欄再逐欄刪到 45 欄，之後再擬合約 4.5 萬步 | 0.01981（還在慢慢降） |
| 不限秩、不限正負的最小平方（下界） | 0.01753 |

公開權重的谷底離 0.020 還有 3e-4 的空間可以拿去換 lambda_eff；亂數起點最好也只剩 2e-4，
而且 error_1 的配對在 h1' 特徵值幾乎重複時會跳（不連續），refit 常卡住。試到最好的一次
三道門檻都滿足，但 lambda_eff = 48.59（比公開高 3.7%），離 ±0.1% 很遠，所以沒放進 pipeline。
推測原因：這組向量當初是和公開權重一起訓練的，換一組權重就配不上這些 7 位元量化過的向量。
