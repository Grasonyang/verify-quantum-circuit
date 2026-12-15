# fit2_structured：化學題（dfthcsos）從零開始的擬合器，「結構化最小平方」路線

目標：不用公開分解的向量或權重當起點，把連續（不量化）的 error_2 壓到公開表的水準（約 0.0132），
再用同一個方法量更便宜形狀的 error_2。數字與結論見最下面「量到的結果」。

## 檔案

| 檔案 | 內容 |
|---|---|
| `core.py` | 目標張量 T（對稱座標 2926 維）、error_2、其他門檻指標、官方函式複核、存檔格式（npz：`U`、`W`、`H2_I`） |
| `control.py` | 校正第 1 步：自己的 error_2 和官方 `dfthc_math` 在公開分解上比對 |
| `lm.py` | 擬合器本體：阻尼 Gauss-Newton（Levenberg-Marquardt）+ 預條件 CG，w >= 0 用 active set 解有界子問題 |
| `init.py` | 起點：`atom`（照原子分組，只用 FCIDUMP 的積分）、`df`（DF 葉子，和舊工具同一個起點）、`rand` |
| `fit.py` | 單一形狀的命令列入口 |
| `multi.py` | 一個程序裡排隊跑多個形狀（`--sequential`），也能把舊工具的 L-BFGS-B 當成其中一個工作來對照 |
| `fit_pqn.py` / `pqn.py` | 主力擬合器：GPU 上的投影 L-BFGS（`--precond none --m 50` 用緊湊表示式，最快）；`kron` 是 Kronecker 預條件版（早期試過，較慢） |
| `prune.py` | 過完備再剪枝：大 B（254）擬合 → 每輪每組剪掉「拿掉後 error_2^2 增量最小」的向量（封閉式精確增量）→ PQN 重擬合 → 剪到 127 |
| `egap_fit.py` | 最後一哩：H2_I 固定，向量與 w 一起動，目標 = error_2^2 + 懲罰（lambda_eff 超過目標、E_gap 低於下限）；結束時官方 `dfthc_math` 複核 |
| `gates.py` | 門檻收尾：向量固定，調 (w, h) 讓 lambda_eff 最小、E_gap 貼下限，官方函式複核（可用 `--device cpu`） |
| `run_baseline.py` / `make_start.py` | 對照組：原封不動跑 `gpu_train.py`；把本資料夾的起點轉成它吃的格式 |
| `profile_cg.py` / `diag_model.py` / `test_lm.py` | 計時、檢查 Gauss-Newton 模型準不準、jvp/vjp/對角線的有限差分測試 |

## 用法

```bash
cd <repo>
.venv/bin/python tools/dfthcsos/fit2_structured/control.py                 # 校正：和官方比對
.venv/bin/python tools/dfthcsos/fit2_structured/fit.py --R 9 --B 127 --C 45 --init atom --w-only 15 \
    --seconds 1800 --out out/fit2_structured/x.npz                         # 從零擬合
.venv/bin/python tools/dfthcsos/fit2_structured/fit.py --R 9 --B 127 --C 45 --start out/fit2_structured/x.npz \
    --lam 1e-8 --seconds 3600 --out out/fit2_structured/x2.npz             # 接續
.venv/bin/python tools/dfthcsos/fit2_structured/gates.py --device cpu --start out/fit2_structured/x.npz \
    --slack 5e-4 --rounds 6 --iters 150 --out out/fit2_structured/x.gated.npz   # 其他門檻 + 官方複核
.venv/bin/python tools/dfthcsos/fit2_structured/multi.py --sequential --seconds 1500 --tag m 9,127,40 9,111,45
```

GPU 記憶體：每個程序上限 3.5 GiB（`core.setup_gpu`），實際用不到 1.5 GiB。一次只跑一個 GPU 程序。

## 方法

模型：`X_rc = sum_b w_rbc u_rb u_rb^T`，殘差 `r = T - X^T X`（X 是 (R*C) x 2926 的矩陣）。

1. **Gauss-Newton 的矩陣乘向量有封閉式**：`H dX = 2 [G dX + (X dX^T) X]`，`G = X X^T`。
   只用到 405 x 405 與 405 x 2926 的乘法，不碰 2926 x 2926。每個外層步只要一次「重」運算（X T）。
2. **混合精度**：GB10 的 fp64 矩陣乘法比 fp32 慢約 30 倍（實測 14 ms 對 0.5 ms）。loss 與梯度用 fp64，
   CG 裡的東西全部 fp32。
3. **Kronecker 預條件**：w 的區塊是 `2 M_r (x) G_rr`（`M_r = (U_r U_r^T)^2`，向量接近平行時接近奇異），
   v 的區塊是 `4 (K_r o N_r) (x) I`。兩個都用小矩陣的 Cholesky 求逆。同一個矩陣也當 LM 的阻尼矩陣。
4. **尺度規範**：向量不正規化（模型是多項式），每個外層步開頭把 |v| 調回 1、尺度併進 w（精確，不改變模型）。
5. **w >= 0 的處理是關鍵**：直接「解完再截成 >= 0」時模型預測和真實下降差很多（rho 約 0.1 到 0.5，阻尼卡在很大的值）；
   拿掉限制時 rho 約 1。所以把子問題當成有界的二次問題解：先在自由變數上解 CG，會變負的 w 定在剛好 0、
   搬到右邊再解，最多 4 輪。這樣 rho 回到約 1，阻尼可以降到最小。
6. **CG 次數自動調整**：模型準（rho > 0.8）而且 CG 被上限截斷時，下一步上限乘 1.5（最多 1500/輪）。
7. **起點 `atom`**：FCIDUMP 的交換積分 `K_pq = (pq|pq)` 把 76 個軌域分出 8 團「同一顆金屬的 5 個 d 軌域」
   （團內 K 約 0.02 到 0.09，其他軌域對約 0）。每組的向量 = 一個中心的軌域、軌域對，加上和它最有關的鄰居；
   最後一組放全部 76 個軌域。這個結構是從積分算出來的；公開分解的統計（8 個中心 + 1 個全域組）只拿來確認。

試過但沒用的：
- 只用 J^T J 對角線當預條件：同樣時間 error_2 0.062 對 Kronecker 的 0.055（DF 起點，約 250 秒）。
- 不限制 w 的正負號（mu = 0）：一開始快，但負權重總量一直長（CP 分解的退化），之後也卡在 0.03 附近。
- 負權重用二次懲罰（mu = 0.1）：w 過 0 的折角讓模型不準（rho 約 0.45）。
- 多執行緒同時跑多個形狀：每個慢約 8 倍，總產出減半，所以改成排隊。

## 量到的結果（2026-12-15，全部從零開始：不用公開分解的向量或權重）

### 主線：(9,127,45)，atom 起點 + PQN（`fit_pqn.py --precond none --m 50`），中途存檔接續 5 次

每段接續都是重新啟動 L-BFGS 記憶（重啟本身沒有壞處，q6 開頭反而變快）。「函數」= 累計函數評估次數，
比秒數可靠（機器上同時有別人的 GPU 工作，每步 8 到 60 毫秒不等）。

| 段 | 檔案 | 這段秒數 | 累計函數 | 結束時連續 error_2（fp64 複核） |
|---|---|---|---|---|
| q3 | `q3_9_127_45.npz`（atom 起點） | 300 | 6.2k | 0.02531 |
| q4 | `q4_9_127_45.npz` | 126 | 8.7k | 0.02221 |
| q5 | `q5_9_127_45.npz` | 2400 | 65k | 0.01416 |
| q6 | `q6_9_127_45.npz` | 3000 | 152k | 0.01350 |
| q7 | `q7_9_127_45.npz` | 1800 | 184k | 0.01341 |
| q8 | `q8_9_127_45.npz` | 613（提早停，已平） | 195k | 0.013408 |
| e7a | `e7a.npz`（q7 → gates → egap_fit） | 約 160（CPU） | — | **官方 0.0134986，所有門檻過** |

（q3 的命令列參數當時沒記在 log 裡；q4 以後都是 `--precond none --m 50 --start 上一段`。）

曲線（q5 內）：1000 步 0.02138、5000 步 0.01887、11000 步 0.01710、21000 步 0.01570、35500 步 0.01473、55900 步 0.01416。
q6：每 1000 步約降 3e-6（後段），q7：30700 步降 8.7e-5。還在降，但越來越慢。

### 其他門檻（`gates.py --device cpu`，向量固定只調 w 與 H2_I，官方 `dfthc_math` 連續值複核）

門檻收尾需要 error_2 的「餘裕」（限制 − 不受限的 error_2）；餘裕越小 lambda_eff 越貴：

| 起點 | 不受限 error_2 | error_2 限制 | 官方 error_2 | lambda_eff | 對公開 46.8625 |
|---|---|---|---|---|---|
| q5 | 0.014156 | +3e-4 | 0.014456 | 46.8858 | +0.050% |
| q6 | 0.013501 | 0.0137（+2e-4） | 0.013700 | 46.8917 | +0.062% |
| q6 | 0.013501 | 0.0136（+1e-4） | 0.013600 | 46.9383 | +0.162% |
| q6 | 0.013501 | 0.0135（0） | 0.013501 | 47.8567 | +2.12% |
| q7 | 0.013414 | 0.013499（+8.5e-5） | 0.013499 | 47.0119 | +0.319% |

E_gap、Lambda、error_1（~1e-13）都過；q7 那列 E_gap 停在 3.930（下限 3.9149），augmented Lagrangian 在餘裕很小時收斂不好。
原因：向量固定時只調 h 的最小 E_gap 是 4.079（下限 3.9149），要把 E_gap 壓到下限只能改 w，error_2 會上升。

**解法（`egap_fit.py`）**：從 q7 的 gates 結果（`q7_gated2.npz`）出發，H2_I 固定，讓向量和 w 一起動，
目標 = error_2^2 + mu (max(0, lambda_eff − 46.933)^2 + 100 max(0, 3.9154 − E_gap)^2)，mu = 1e-4 跑 1500 步、再 1e-3（CPU，約 3 分鐘）。

| 檔案 | 官方 error_2（連續） | E_gap（下限 3.914898） | Lambda | lambda_eff | 對公開 | error_1 |
|---|---|---|---|---|---|---|
| **`e7a.npz`**（l_tgt +0.15%） | **0.0134986** | 3.917731 | 283.104 | 46.93509 | **+0.155%** | 9.8e-14 |
| `e7b.npz`（l_tgt 46.886） | 0.0135022 | 3.913964 **低於下限，不合格** | 283.099 | 46.91224 | +0.106% | 1.0e-13 |

e7a 是本輪的達標檔：從零開始（atom 起點），連續 error_2 ≤ 0.0135，E_gap、Lambda、error_1 都過，lambda_eff 在 0.3% 內。
e7b 顯示懲罰是軟的：lambda 目標壓太緊會把 E_gap 推過下限，用的時候要留 E_gap 餘裕或改成硬限制。

### 過完備再剪枝（`prune.py`，tag p254）

- 第一段 B = 254（atom 起點，PQN 500 秒、4 萬步）：error_2 = **0.00614**（比 fit2_landscape 的一階法 0.0171 低很多）。
- 剪枝：每輪每組剪「增量最小」的向量（frac 0.15，每輪重擬合只有 300 步）。B 254→235 0.0101、→219 0.0131、→205 0.0165、
  →193 0.0190、→168 0.0272、→146 0.0309、→128 0.0318、127 約 0.032。剪掉的資訊重擬合 300 步補不回來。
- 剪到 127 之後 PQN 1500 秒（`p254_polish.npz`）：98k 步 0.01374。
- 和主線用「B = 127 的函數評估次數」對齊：主線約 98k 次時 0.01377。幾乎一樣，而且剪枝路線還多花了 4 萬次 B = 254 的評估。
  **這次的剪枝做法沒有比直接擬合好**；B = 127 的盆地看起來是同一個「慢慢往下」的長谷，起點不是瓶頸。

### 其他形狀（同一方法：atom 起點 + PQN，1000 秒 + 接續）

「累計函數」相同時比較（機器負載不同，秒數不能直接比）。全部是連續 error_2、fp64 複核、還沒收門檻：

| 形狀 | 檔案 | 時間 | 累計函數 | error_2 | 同函數次數時 (9,127,45) 的值 |
|---|---|---|---|---|---|
| (9,127,40) | `s1_9_127_40.npz` | 1000 秒 | 70k | 0.017361 | 約 0.0142（q5 末） |
| (9,127,40) | `s2_9_127_40.npz` | +1400 秒 | 115k | **0.016826** | 0.01366（q6 第 5 萬步） |
| (8,127,45) | `s1_8_127_45.npz`（atom，`--n-global 0`） | 1000 秒 | 68k | 0.018594 | 約 0.0142 |
| (8,127,45) | `s2_8_127_45.npz` | +800 秒 | 106k | **0.018058** | 約 0.0137 |

兩個都還在降（(9,127,40) 最後 1 萬步降約 8e-5；(8,127,45) 最後 1 萬步降約 1.5e-4），但和 (9,127,45) 的差距約 0.003 到 0.0045，
離 0.0135 還遠；以 (9,127,45) 後段「每 3 萬步降約 1e-4」的速度看，光靠多跑時間追不上（估計，沒量）。

### fit2_landscape / fit2_targets 的紀錄（別的 builder，唯讀）

- fit2_landscape：一階法多起點在 B = 127 停在 0.0306；同法 B = 254 在 8000 步到 0.0171（T1），接著剪枝（重擬合太少）到 127 變 0.0488。
  L2（五個形狀的梯子，cholr 起點，一階法，最後一筆 08:44）：(9,127,45) 0.01768 / 0.01763、(9,127,40) 0.02041、(8,127,45) 0.02349、(9,111,45) 0.02306。
- fit2_targets：兩段式目標矩陣法停在約 0.10。`measure_public.json`：公開表量化後 error_2 = 0.019999。
- fit2_structured 早期：LM（`lm.py`）atom 起點約 20 分鐘到 0.0284；舊工具 `gpu_train.py`（scipy L-BFGS-B）從 atom 起點 467 秒 0.0488、從 a4 接續 0.0307。

### 重現主線

```bash
O=out/fit2_structured; F=tools/dfthcsos/fit2_structured/fit_pqn.py
.venv/bin/python -u $F --R 9 --B 127 --C 45 --init atom --precond none --m 50 --seconds 1000 --out $O/r1.npz
.venv/bin/python -u $F --R 9 --B 127 --C 45 --start $O/r1.npz --precond none --m 50 --seconds 3000 --out $O/r2.npz   # 重複接續直到夠低
.venv/bin/python -u tools/dfthcsos/fit2_structured/gates.py --device cpu --start $O/r2.npz --e2-target 0.013499 --rounds 12 --iters 400 --out $O/r2.gated.npz
.venv/bin/python -u tools/dfthcsos/fit2_structured/egap_fit.py --start $O/r2.gated.npz --mus 1e-4,1e-3 --steps 1500 --out $O/r2.final.npz
```
本輪實際的檔案鏈：q3 → q4 → q5 → q6 → q7（`--start` 接續）→ `q7_gated2.npz` → `e7a.npz`。
