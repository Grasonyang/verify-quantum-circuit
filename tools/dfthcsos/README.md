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
| `shapes.py` | #9：逐點掃 (R, B, C, brot, J) 的 T、Q，loader Toffoli 的兩種估計，只換 J 時 loader 的打平門檻 |
| `feasibility.py` | #9：從目前的分解改出新形狀（刪欄／拆欄、刪向量、刪區塊、重新量化），算 error_2 谷底，夠低就 refit |
| `wordsearch.py` | #9：二體 word 一次改一個 ±1 的局部搜尋，看 word 的自由度能把 error_2 壓多低 |
| `qat.py` | #10：向量也能動時的 error_2（T 的特徵分解）與各指標對 Givens 角度的梯度 |
| `retrain.py` | #10：量化感知重訓，continuous（角度 + w 連續最佳化）與 anneal（拉回整數格點） |
| `test_qat.py` | `qat.py` 的測試（官方解碼、有限差分） |
| `loader_compile.py` | 自寫 angle loader 編譯器（#11）的主程式：angle word → `angle_k_*.kmb`，並用官方模擬檢查 |
| `loader_table.py` | 每個 ANGLE_k 的差分 delta、kernel 組合、dead word |
| `loader_synth.py` | 一個 loader 的合成：快取 → 乘積 → 線性剩餘 → 反算 |
| `loader_blocks.py` | 乘積的分解：block 貪婪法 |
| `loader_circuit.py` | 追蹤每個 qubit 是位址的哪個函數，產生閘與 `.kmx` 文字 |
| `gf2.py` | GF(2) 線性代數（向量是 Python int） |
| `test_loader.py` | 編譯器的測試（小亂數表編譯後用官方模擬讀回比對） |

## 自寫 angle loader 編譯器（#11）

```bash
.venv/bin/python tools/dfthcsos/loader_compile.py --words <submission.npz> --out <資料夾> --tries 8   # 約 30 秒
.venv/bin/python tools/dfthcsos/loader_compile.py --words <npz> --out <資料夾> --J 3                  # 換 J
.venv/bin/python -m unittest tools/dfthcsos/test_loader.py
```

`--words` 是含 `angle_words` 的 npz（`build.py` 寫出的 `submission.npz` 就有），或一個 loader 資料夾。
把輸出的 `angle_k_*.kmb` 和同一份 `submission.npz` 放在一起就是完整提交；word 不同時用
`build.py --loaders <輸出> --tree <npz> --weights <npz>` 重新 refit。

**ANGLE_k 的契約**（官方 `SCORING_README.md`）：75 個 word 每 J 個一批，ANGLE_k 把
`batch[k] XOR batch[k-1]` XOR 進 `word_0..word_{J-1}`（各 brot 個 qubit），`selection` 剛好
`ceil(log2(1219)) = 11` 個 qubit，其他 qubit 用完要歸零、不留相位；同一個電路正向、反向各跑一次，
Toffoli 數是模擬時每個 shot 實際執行的 CCX/CCZ/CSWAP 平均（兩趟合計）。每個電路最多 128 qubit。

**做法**（和公開 loader 同一類：先快取 feature，再用乘積，最後量測反算）：

1. 位址拆成 bank（高 7 位元，77 個）× low（低 4 位元，16 欄）。
2. kernel：λ·delta = 0 的 word 位元組合在正向（暫存器裝 batch[k-1]）和反向（裝 batch[k]）時值一樣，
   疊到一個 pivot qubit 上就是免費的 feature，而且 pivot 的 delta 會自動對。公開表每個 word 的
   bit5 xor bit6 都是固定的 low 乘積，所以 k ≥ 1 的 loader 各有 5 個。
3. 快取：bank 與 low 的位元單項式 AND 進 ancilla，直到所有「只看 bank」與「只看 low」的函數都是
   現有 qubit 的 XOR（69 + 11 − kernel 個 Toffoli）。
4. 乘積：模掉這些之後每個輸出是 76 × 15 的矩陣。`(A(a)+L(y))·(A(b)+L(x))` 一個 Toffoli 貢獻
   `a⊗x + b⊗y`，用 CX 扇出加進一組輸出。6 個輸出一個 block：只要每個 bank 的那一列落在
   `span{c⊗x, c⊗y}` 裡，bank 係數就能線性解，所以只需貪婪地挑「c⊗平面」張出包含 RS（約 76 維）的空間。
5. 線性剩餘用 CX/X 補，ancilla 用 HMR + 條件 CZ 反算（不花 Toffoli）。

**結果**（current best 的 npz，官方驗證 3 個 salt 都 PASS，margin 不變）：

| | 一趟 Toffoli | T | Q | cost |
|---|---:|---:|---:|---:|
| 公開 loader（ozertuu） | 3,220 | 12,862 | 405 | 244,112,066.19 |
| 本編譯器，每欄配對（`--method columns`） | 4,210 | 14,842 | 405 | 281,691,127.85 |
| 本編譯器，block（預設，`--tries 8`） | **3,651** | 13,724 | 405 | 260,472,243.54 |
| 本編譯器，J = 3（25 個 loader） | 4,919 | 16,260 | 391 | 297,936,023.38 |

- 每個 loader：k = 0 是 80 + 195，group 開頭（1、5、7、11，30 個獨立輸出）75 + 195，
  其他（23–24 個獨立輸出）75 + 151–156。公開的是 238–244 與 199–205。
- **J = 3 比 J = 5 差 14%**：每個 loader 都要付約 80 的快取，25 個 loader 比 15 個多付約 800；
  Q 只少 14（405 → 391）。J = 3 要贏 J = 5 的 3,651，一趟得低於約 3,900；要贏公開的 3,220，得低於約 3,450。
  另外 J = 3 的分批破壞了 bit5 xor bit6 的 kernel。
- **換 word 表也能編**：dead word 全換亂數（919 個不同）→ 4,467、PASS；dead word 只換 bit 1–5、保留
  bit 0 與 bit5 xor bit6 → 3,742、PASS；改一個 live word（±1）→ 3,658，`build.py` refit 後三個 salt 都
  PASS（cost 260,738,895.69）。改 40 個 live word 時 refit 回不到門檻內（不是 loader 的問題）。

**為什麼還差 431**：這個架構下，block 法每個輸出約 6.4 個乘積已接近「通用資料」的極限
（block 太小沒得共用，太大則找不到落在 RS 裡的 c⊗平面，要先加浪費的方向）。公開 loader 每個輸出約 5 個，
靠的是和 word 表一起設計：dead word 的值被設成讓特定 block 裡出現低秩元素、整欄歸零（作者在 GPU 上搜了
數小時），group 開頭的 loader 則改用 bank 8 位元 × low 3 位元、快取 143 個 bank 函數並在 82 個 ancilla 裡
滑動。把 dead word 隨機化，本編譯器的結果也會變差（3,651 → 3,742 / 4,467），表示公開表的 dead word
確實帶著結構。下一步可能的方向：dead word 與分解一起搜、group 開頭 loader 的 low 3 位元 + 滑動快取。

## 哪些是自己的、哪些是沿用的

| 部分 | 來源 |
|---|---|
| 15 個 loader 電路 `angle_k_*.kmb`（一趟 3,220 Toffoli） | 沿用公開的 ozertuu 資料集；自寫編譯器 `loader_compile.py`（#11）目前一趟 3,651，還比不上，所以 pipeline 預設仍用公開的 |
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

## 形狀掃描（issue #9，2026-12-10）

```bash
.venv/bin/python tools/dfthcsos/shapes.py                             # 成本表，約 2 秒
.venv/bin/python tools/dfthcsos/feasibility.py --C 44                 # 一個形狀的可行性，約 1～3 分鐘、1 GB
.venv/bin/python tools/dfthcsos/wordsearch.py --C 44 --sweeps 15      # word 局部搜尋，約 20 分鐘、1.5 GB
```

### lambda_eff 幾乎不能降：任何形狀都 > 46.7862

`lambda_eff^2 = E_gap * (2 * pos - const)`，而 `const = E_upper - ecore + eta * beta_1 = -559.1325`
只由官方固定的位移決定（提交的 `H1_I`、`Hsym_lower` 會被忽略）。`pos >= 0`、`E_gap > 3.914898`，
所以任何提交都有 `lambda_eff > sqrt(3.914898 * 559.1325) = 46.7862`。目前 46.8625 只高 0.17%
（`pos` = 0.92）。實測也一樣：在目前的形狀把單一門檻放寬後 refit，

| 放寬 | lambda_eff | 變化 |
|---|---:|---:|
| 不放寬 | 46.86253 | |
| error_2 放寬 0.0005 | 46.85875 | −0.008% |
| error_1 放寬 0.0005 | 46.86220 | −0.0007% |
| E_gap 下限降 0.01 | 46.80360 | −0.13%（就是 sqrt(E_gap) 的比例） |

所以「同樣的 lambda_eff」幾乎一定成立，**形狀能不能用只看 error_1、error_2 過不過得了門檻**；
多給自由度（C 變大）也換不到更低的 lambda_eff（下表 C = 46～50）。

### 成本：heuristic 是階梯，loader 只能估計

- heuristic（state prep + Givens）用 `costs.py` 逐點精確算。內層 QROAM 的 `ceil((B+1)/16)` 在
  B = 111、95、79 換階，所以 B 要剛好落在階梯下緣；C 每少一欄約 −0.6%；Q 幾乎不動（405 裡 287 是內層暫存，
  由 B、brot 決定的 k = 4 鎖住）。
- loader 一趟的 Toffoli 從目前的 3,220 換算，**是估計**：linear = 和「位址數 × 位元數」成正比；
  sqrt = 公開 loader 是布林函數合成（每個電路 199～244 個 CCX，接近 sqrt(1219 × 35) = 206），
  每個電路按 sqrt(位址數 × 輸出位元數) 換算。縮小形狀時 sqrt 比較保守。

### 結果（J = 5；「固定向量」= word 不動、只 refit 權重）

| 形狀 (R,B,C,brot) | 改法 | loader 估計 sqrt / linear | T | Q | T·Q 變化 sqrt / linear | error_2 谷底 | 可行？ | lambda_eff | cost | 對 244,112,066 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| (9,127,45,7) | 目前 | 3,220 | 12,862 | 405 | 0 | 0.01969 | 是 | 46.86253 | 244,112,066 | 0 |
| (9,127,44,7) | 每個 r 刪 1 欄 | 3,220（不用重編） | 12,781 | 405 | −0.63% | 0.02087（收斂）；word 搜尋 15 輪後 0.02062 | 否 | — | 若可行約 242.6M | 若可行約 −0.6% |
| (9,127,43,7) | 刪 2 欄 | 3,220 | 12,702 | 405 | −1.24% | 0.02321 | 否 | — | — | — |
| (9,127,42,7) | 刪 3 欄 | 3,220 | 12,623 | 405 | −1.86% | 0.02495 | 否 | — | — | — |
| (9,127,40,7) | 刪 5 欄 | 3,220 | 12,464 | 405 | −3.09% | 0.02993 | 否 | — | — | — |
| (9,111,45,7) | 每個 r 刪 16 個向量 | 3,024 / 2,840 | 12,033 / 11,664 | 405 | −6.45% / −9.31% | 0.1986 | 否 | — | — | — |
| (9,95,45,7) | 刪 32 個向量 | 2,814 / 2,459 | 11,176 / 10,466 | 405 | −13.1% / −18.6% | 0.5013 | 否 | — | — | — |
| (8,127,45,7) | 刪 1 個 r 區塊 | 3,048 / 2,885 | 12,119 / 11,793 | 404 | −6.01% / −8.54% | 0.0871 | 否 | — | — | — |
| (9,127,45,6) | word 四捨五入成 6 位元 | 2,981 / 2,760 | 12,084 / 11,642 | 400 | −7.21% / −10.6% | 0.4230 | 否 | — | — | — |
| (9,127,46,7) | 拆 1 欄 | 3,220 | 12,940 | 405 | +0.61% | 0.01962 | 是 | 46.86244 | 245,592,002 | +0.61% |
| (9,127,47,7) | 拆 2 欄 | 3,220 | 13,020 | 405 | +1.23% | 0.01955 | 是 | 46.86242 | 247,110,218 | +1.23% |
| (9,127,48,7) | 拆 3 欄 | 3,220 | 13,098 | 405 | +1.83% | 0.01950 | 是 | 47.14093（refit 沒收斂，E_gap 多 0.046） | 250,068,039 | +2.44% |
| (9,127,50,7) | 拆 5 欄 | 3,220 | 13,270 | 407 | +3.68% | 0.01939 | 是 | 46.86297 | 253,101,734 | +3.68% |

error_2 谷底是 w >= 0 時 L-BFGS-B 只壓 error_2 的結果（3,000 步；C = 44 跑到收斂）。
可行的形狀都做了完整 refit（margin 1e-6，官方 `evaluate_dfthc_angle_words` 複核）。

**word 局部搜尋（C = 44）**：二體 word 一次改一個 ±1，15 輪共改了 6,701 個 word（全部 85,725 個的 7.8%），
error_2 谷底 0.02116 → 0.02062（只擬 w、L-BFGS-B 跑到收斂是 0.02087），每輪的進步從 7e-5（第 2 輪）降到 4e-6（第 15 輪），看起來停在 0.0206 左右，到不了 0.020。
7 位元的 word 對 error_2 非常敏感：把 word 四捨五入成 6 位元（約一半的 word 動 1 個 LSB）error_2 就從 0.0197 變成 0.42。

### 只換 J（分解、word 都不變，可行性和目前一樣）

J 只影響 loader：Q 每多一個 word 多 7 個 qubit，K = ceil(75 / J) 個電路。
下表是 loader 一趟要壓到多少 Toffoli，cost 才會打平或省 3%（`shapes.py` 的 `loader_break_even`）：

| J | K | Q | 打平：一趟 ≤（每個電路） | 省 3%：一趟 ≤（每個電路） |
|---:|---:|---:|---:|---:|
| 3 | 25 | 391 | 3,450（138.0） | 3,250（130.0） |
| 4 | 19 | 398 | 3,333（175.4） | 3,137（165.1） |
| 5 | 15 | 405 | 3,220（214.7，目前） | 3,027（201.8） |
| 6 | 13 | 412 | 3,111（239.3） | 2,921（224.7） |
| 7 | 11 | 419 | 3,005（273.2） | 2,819（256.2） |
| 8 | 10 | 426 | 2,903（290.3） | 2,720（272.0） |

### 結論

- 從目前的分解出發，**沒有任何比目前便宜的 (R, B, C, brot) 是可行的**：刪欄、刪向量、刪區塊、降位元
  之後 error_2 的谷底都超過 0.020，word ±1 的局部搜尋也補不回 C = 44 的缺口。
- 因為 lambda_eff 被釘在 46.79～46.86，形狀若要省 ≥3%，需要一份在新形狀上重新訓練（含量化）的分解，
  只要 error_1、error_2 過門檻，cost 就大約是 `46.86 × T × Q`。值得訓練的目標依保守估計：
  (9,127,45,6) −7.2%、(9,111,45,7) −6.5%、(8,127,45,7) −6.0%、(9,127,40,7) −3.1%（不用重編 loader）。
- 可以直接交給 #11 的形狀只有目前的 (9,127,45,7)：分解不動，降本只能靠 loader（每個電路的 Toffoli，或換 J）。

## 量化感知重訓（issue #10，2026-12-10）

```bash
.venv/bin/python tools/dfthcsos/retrain.py continuous --C 40 --rounds 8 --out c40.npz            # 約 0.3 秒／步、1 GB
.venv/bin/python tools/dfthcsos/retrain.py anneal --C 40 --start c40.npz --iters 200 --out a40.npz
.venv/bin/python -m unittest tools/dfthcsos/test_qat.py
```

`qat.py` 讓向量也能動：error_2 的一次項用 T 在對稱座標裡的特徵分解（只留 |lam| > 1e-6，約 1,040 個），
梯度經過 Givens 樹傳回角度（和官方 `reconstruct_u_vectors` 一致，有限差分檢查過）；
error_1、pos、neg 對向量的梯度也有（經過 h1'）。

### 結果：四個目標形狀都過不了 error_2 ≤ 0.020

error_2 是瓶頸（#9），所以先只訓練 error_2；量化後的 error_2 都遠高於 0.020，error_1、E_gap 的 refit 就沒有意義
（C = 40 試過放寬 error_2 再 refit：起點 error_1 = 2.19，augmented Lagrangian 發散）。

| 形狀 (R,B,C,brot) | T·Q | 只擬 w（#9） | 連續、不量化（本票） | 量化後最佳 | 最佳的方法 | 可行？ |
|---|---:|---:|---:|---:|---|---|
| (9,127,45,7) 對照 | 0 | 0.01969 | 0.01416（3,000 步） | 0.01969（公開 word）；本票的量化最好 0.0340 | — | 是（公開解） |
| (9,127,40,7) | −3.1% | 0.0299 | 0.01780（約 7,000 步，仍在慢慢降） | **0.0284** | 從公開 word 做 ±1 局部搜尋 26 輪 | 否 |
| (9,127,45,6) | −7.2% | 0.4230 | 0.01416（向量和 7 位元相同） | 0.0972 | 退火 | 否 |
| (8,127,45,7) | −6.0% | 0.0871 | 0.01998（約 7,000 步） | 0.0499 | 退火 | 否 |
| (9,111,45,7) | −6.5% | 0.1986 | 0.02108（約 7,000 步） | 0.0523 | 退火 | 否 |

試過的量化方法（都從連續解出發，除了 ±1 搜尋）：

| 方法 | (9,127,45,7) 對照 | (9,127,40,7) | 說明 |
|---|---:|---:|---|
| 直接四捨五入（同一組 w） | 0.026～0.127 | 0.26 | 連續解平均離原本的 word 1.9～6.8 個 word，四捨五入的誤差很大 |
| 逐步凍結（7 或 14 個比例，每次凍結捨入代價最小的角度，其餘再最佳化） | 0.0340 | — | 凍結到 93% 時已經 0.0205，最後 7% 沒有東西可以補償 |
| 退火（sin² 懲罰，mu 每階段加倍，16 階段） | 0.0348 | 0.0467 | 連續的 error_2 隨懲罰一路上升，四捨五入後仍有約 10% 的角度離格點 > 0.25 |
| 逐向量量化（一次一個向量：捨入 + 精確 ±1 搜尋，每 100 個重擬 w、其餘連續再最佳化） | 0.0484 | — | 先做輕的向量或重的向量都一樣差 |
| straight-through + Adam（前向用捨入後的 word） | 發散（0.06～0.17） | 發散 | Adam 把每個角度的步伐正規化，幾千個角度同時跨過格點 |
| ±1 局部搜尋（`wordsearch.py`，停在格點上） | — | 0.0315 → **0.0284** | 26 輪（0.028386）後每輪只進步約 7e-6，停在 0.028 左右 |

其他檢查：
- **w 不限正負**（官方允許，但 Lambda 用 |w| 加總）：C = 40 只擬 w 的谷底 0.0299 → 0.0277，
  代價是 sum(‖w‖₁² − (Σw)²) = 96（Lambda 多約 24，lambda_eff 約 +4%），不划算。
- **換 Givens 樹**：同一組連續向量，四捨五入後 u uᵀ 的平均誤差：公開樹 0.041（7 位元）／0.101（6 位元），
  平衡二元樹 0.050／0.096，鏈狀或星狀 0.092／0.150。公開樹已經比這些簡單的樹好，換樹幫不了量化。

### 結論

- 量化是主要的障礙：連續、不量化時 (9,127,45) 能到 0.0142，(9,127,40) 能到 0.0178；但 7 位元的格點每個向量的
  u uᵀ 誤差約 0.04（error_2 的門檻只佔 ‖T‖ = 12.18 的 0.16%），本票的四種量化方法都把連續解量化到 0.034 以上，
  連目前形狀都做不回公開的 0.0197。公開的 word 不是「連續最佳解四捨五入」得到的（從它出發做連續最佳化，
  角度平均會移動 1.9 個 word）。
- (8,127,45,7)、(9,111,45,7) 連不量化都只到 0.020～0.021，不可能可行。
- (9,127,45,6)：6 位元的捨入誤差是 7 位元的 2.5 倍，量化後 0.097。
- (9,127,40,7)：停在格點上的 ±1 搜尋最好，0.0284，離 0.020 還很遠。
- 要更進一步需要和公開作者同級的量化訓練（推測是 GPU 上長時間的 QAT），單執行緒 CPU 幾小時做不到。
  **本票的四個形狀都不可行，沒有 npz 可交給 #11。**
