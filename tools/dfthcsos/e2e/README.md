# e2e：化學題（dfthcsos）第一份「完全自製」提交的流水線

目標：不用公開的向量、權重、word、loader，從我們自己的連續擬合一路做到官方驗證：
連續擬合 → Givens 樹上的角度 → 7 位元 word（量化時可以把 loader 想要的 GF(2) 關係當限制）
→ 一體 word → regauge → 自己的 loader 編譯器 → 組 submission → `scripts/verify.sh dfthcsos`。

數字與結論見最下面「量到的結果」（2026-12-15）。產物都在 `out/e2e/`（git 不追蹤）。

## 檔案

| 檔案 | 做什麼 |
|---|---|
| `prep.py` | 連續 checkpoint（`U`、`W`、`H2_I`）→ 用官方 `dfthc_math.evaluate_dfthc_vectors` 複核 error_2 → 在 Givens 樹（預設公開的 tree_edges）上編成連續角度。輸出 `theta`、`w`、`h`、`tree` |
| `squant.py` | 帶結構的量化器（主程式）。結構 = bit-0 wire：wire (k,j) 要求每個位址 bit0(word 5k+j) = bit0(word 5(k-1)+j)，loader k 的輸出秩少 1。wire 依敏感度估價取最便宜的 n 條。凍結時被 wire 綁住的 word 捨入到指定奇偶；座標下降只用保奇偶的移動（±2、自由 word ±1、整條鏈一起 ±1）。`--torch` 用 GPU（`tlbfgs.py`），`--anneal` 改用退火，`--from-frozen` 只做座標下降，`--brot` 改位元數 |
| `tlbfgs.py` | 凍結階段的最佳化器：GPU 上的投影 L-BFGS（torch，緊湊表示式，同 fit2_structured/pqn.py），角度空間、w >= 0。也有退火版 `anneal` |
| `gqat.py` | 舊版 GPU 最佳化器（scipy L-BFGS-B + GPU 函數，每步約 120 ms，比 tlbfgs 慢 3 倍）與快速 Givens 解碼（一次 gather + prod） |
| `vfreeze.py` | 實驗：整條向量一起凍結，其餘向量在 U 空間用 PQN 擬合。前段好、最後很差（見結果），沒有採用 |
| `finish.py` | 量化後：一體 word（h1' 的特徵向量 → 依 wire 奇偶捨入 → 保奇偶座標下降，和 (w,h) 的 refine 交替）→ regauge（bit5 xor bit6 全改成 0，精確、免費、不動 bit 0）→ 每個 loader 的輸出秩。`--e2-limit` 是診斷用 |
| `glns.py` | 實驗：在全部量化的解上，每輪放開 4% 角度 GPU 最佳化再凍結回去（大鄰域搜尋）。C=50 一輪只少 2e-6，中止 |
| `compile_b.py` | `loader2/compile_tri.py` 的複本，多 `--brot`、`--J` |
| `loadercurve.py` | 只看 loader：在自製表上直接把 bit 0 改成滿足 n 條 wire（不管誤差），量 loader 價錢 |
| `run_point.sh` / `run_point_b.sh` | 一個量化結果 → finish → 編 loader → `build.py`（refit 權重、官方指標）→ 兩個 salt 的官方驗證。`_b` 版可用 `BROT`、`J` 環境變數 |

## 重現

```bash
cd <repo>
cp out/fit2_structured/q6_9_127_45.npz out/e2e/ckpt_q6.npz          # 連續 error_2 0.0136985（官方複核）
.venv/bin/python tools/dfthcsos/e2e/prep.py --ckpt out/e2e/ckpt_q6.npz --out out/e2e/start_q6.npz
# h 的起點（連續解的門檻收尾，CPU 約 6 分鐘）
(cd tools/dfthcsos/fit2_structured && ../../../.venv/bin/python gates.py --device cpu \
   --start ../../../out/e2e/ckpt_q6.npz --slack 3e-4 --rounds 6 --iters 150 --out ../../../out/e2e/ckpt_q6_gated.npz)
# 量化（GPU，約 15 分鐘；--wires n 取最便宜的 n 條 wire）
.venv/bin/python -u tools/dfthcsos/e2e/squant.py --start out/e2e/start_q6.npz --wires 40 --torch --sweeps 0 \
    --h out/e2e/ckpt_q6_gated.npz --fracs 0.03,0.08,0.15,0.25,0.4,0.6,0.8,1.0 --gpu-iters 4000 --out out/e2e/t45_w40.npz
.venv/bin/python -u tools/dfthcsos/e2e/squant.py --from-frozen out/e2e/t45_w40_frozen.npz --sweeps 15 --out out/e2e/t45_w40_cd.npz
tools/dfthcsos/e2e/run_point.sh t45_w40 out/e2e/t45_w40_cd.npz          # finish → loader → build → verify
# brot 8（第一份過門檻的自製提交，見結果）
.venv/bin/python -u tools/dfthcsos/e2e/squant.py --start out/e2e/start_q6.npz --brot 8 --wires 0 --torch --sweeps 0 \
    --h out/e2e/ckpt_q6_gated.npz --fracs 0.05,0.2,0.5,1.0 --gpu-iters 3000 --out out/e2e/b8_w0.npz
.venv/bin/python -u tools/dfthcsos/e2e/squant.py --from-frozen out/e2e/b8_w0_frozen.npz --sweeps 4 --out out/e2e/b8_w0_cd.npz
BROT=8 J=4 tools/dfthcsos/e2e/run_point_b.sh b8_w0 out/e2e/b8_w0_cd.npz
```

GPU：一次只跑一個程序，上限約 3.6 GiB（實際 < 1 GiB）。CPU：座標下降單核約 1.5 GB；loader 編譯 8 核。

## 量到的結果（2026-12-15）

起點：`out/fit2_structured/q6_9_127_45.npz`（複製成 `out/e2e/ckpt_q6.npz`），官方 `dfthc_math` 連續 error_2 = **0.0136985**。
誤差門檻 0.020（平方 4.0e-4）；下面「懲罰」= 量化後 error_2^2 − 連續 error_2^2。

### 1. 第一份完全自製、官方驗證 PASS 的提交（brot 8）

| 項目 | 值 |
|---|---|
| 形狀 | (R,B,C) = (9,127,45)，**brot 8、J 4**（19 個 loader） |
| 量化 | `squant.py --brot 8`，4 階段 × 3000 步 + 5 輪座標下降：error_2 0.018572（懲罰 1.57e-4） |
| loader | `compile_b.py`：一趟 4,902 Toffoli（每個 258） |
| refit 後 | error_1 = error_2 = 0.019999，E_gap 3.914899，lambda_eff 46.87793（公開 46.86253，+0.033%） |
| T、Q | 15,194、689（brot 8 讓內層 QROAM 的規則改成 k=5，Q 從 405 跳到 689） |
| **官方 cost** | **490,749,371**（salt e2e1、e2e2 都 PASS；公開 244,112,066 的 2.01 倍） |
| 位置 | `out/e2e/b8_w0/sub/`（verify 結果在 `out/e2e/b8_w0/verify_s1|s2/`） |

完全沒用公開的向量、權重、word、loader；只沿用公開的 Givens 樹（tree_edges）。
brot 7 在這個擬合上**過不了** error_2 門檻（下一節），所以只能先用 brot 8 拿到一份能過的。

### 2. brot 7：結構多寡 vs 量化後 error_2 vs loader（同一個擬合、同一個量化設定）

量化設定：8 階段（凍結比例 0.03…1.0）× 每階段 4000 步 GPU L-BFGS，之後保奇偶座標下降。
loader 用 loader2 的 tri 編譯器（4 個種子），regauge 後每個 loader 先有 5 個 kernel（秩 35 → 30）。

| wire 數 | 輸出秩合計 | loader（一趟） | 凍結後 error_2 | 座標下降後 | 懲罰（平方） | 若能過門檻的 cost（lambda 46.878） |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 450 | 4,033（實表） | 0.022928 | 0.022861 | 3.35e-4 | 275.1M |
| 20 | 430 | 3,916（實表） | 0.023418 | 0.023256 | 3.53e-4 | 270.6M |
| 40 | 410 | 3,792（實表） | 0.025149 | 0.024929 | 4.34e-4 | 265.9M |
| 60 | 390 | 3,653（loadercurve） | — | — | — | 260.6M |
| 65 | 385 | 3,622（實表） | 0.031334 | 0.031146 | 7.82e-4 | 259.5M |
| 公開表（我們的編譯器） | 385 | 3,580 | — | 0.0197（公開 word 的 error_2 谷底，舊量測） | — | 257.8M（官方驗證） |
| 公開表 + 公開 loader | 385 | 3,220 | — | 0.0197 | — | 244.1M |

- 每條 wire 讓 loader 少約 6.0 Toffoli／趟（0→65 條：4,033 → 3,622）；秩合計 385 時我們的 loader 3,622，公開表 3,580。
- 便宜的 40 條 wire 每條約 2.5e-6（平方單位）；第 41～65 條（含 batch 0、1 的）每條約 1.4e-5，貴 5 倍以上。
- 一體 word 也要守 wire：w0 的一體座標下降後 error_1 0.024，w40 是 0.035（refine 前），都還要靠 (w,h) 的 refine 壓到 0.02。
- 所有 brot 7 的點都過不了 error_2 門檻，所以表中 cost 是「如果過了」的值（T、Q 由 costs.py 算，loader 是實際編出來的數）。
  實表的 build（`out/e2e/t45_w*/build.log`）都在 land 階段失敗，沒有寫出提交。

### 3. 量化器的其他嘗試（都是 C=45、無結構）

| 做法 | 結果 error_2 |
|---|---:|
| 舊 `quantize.py freeze`（CPU，9 階段 × 300 步 + 25 輪座標下降） | 0.026443 |
| GPU scipy L-BFGS-B（`gqat.py`），每階段 3000／6000 步 | 3% 凍結時 0.0175／0.0170，10% 時 0.0210／0.0207（太慢，中止） |
| 整條向量凍結 + U 空間 PQN（`vfreeze.py`） | 15% 時 0.0184（比角度凍結好），全部凍結 0.0508（差） |
| 退火（sin^2 懲罰，10 階段 × 3000 步） | 連續 0.0228 時仍有 16% 角度離格點 > 0.25，直接捨入 0.0588（失敗） |
| **角度凍結 + GPU torch L-BFGS（採用）** | 0.022861 |
| 同上，慢排程 12 階段 × 5000 步 + 5 輪座標下降 | 0.021716（懲罰 2.84e-4，比 8 階段 × 4000 步少 15%） |
| 同上，C = 50（連續 0.013606，多 5 欄） | 0.021734（懲罰 2.87e-4，比 C=45 少 14%） |
| brot 8（同上，4 階段 × 3000 步） | 0.018572（懲罰 1.57e-4，約 brot 7 的一半，不是 1/4） |

### 4. 讀法與門檻（估計，不是量測）

模型：量化後 error_2^2 ≈ 連續 error_2^2 + 懲罰(wire 數)，懲罰用上面量到的值；門檻（含 1e-6 餘量）平方 4.0e-4。
這是加法假設，懲罰其實可能隨擬合改變（C=50 少 14% 就是例子），所以下面只是量級。

| 情境 | 需要的連續 error_2 | 過了的 cost |
|---|---|---|
| 無結構、目前最好的量化（懲罰 2.84e-4） | ≤ 0.0108（現在 0.0137） | 275.1M（loader 4,033） |
| 無結構、快排程（懲罰 3.35e-4） | ≤ 0.0081 | 275.1M |
| 40 條 wire（懲罰約 2.84e-4 + 0.99e-4） | ≤ 0.0041 | 265.9M |
| 65 條 wire（約 2.84e-4 + 4.47e-4 > 4.0e-4） | 不可能（連續誤差 0 也過不了） | 259.5M |

要贏 244.1M：
- 用我們的 loader：65 條 wire 時 3,622／趟，即使 lambda_eff 到理論下限 46.786，cost 仍 ≥ 258.9M。
  這個形狀上只靠 bit-0 wire 不可能贏；要嘛 loader 再少約 400／趟（等於再多約 67 個秩），要嘛編譯器變強。
- 用公開等級的 loader（秩合計 385 → 3,220）：cost ≈ 244.1M × lambda_eff / 46.8625，最多打平（lambda_eff 下限只差 0.16%）；
  而且要讓「量化 + 65 條 wire」的懲罰降到 4.0e-4 − 1.9e-4 = 2.1e-4 以下，是現在（約 7.3e-4）的 1/3.5。

瓶頸排序（依上面的數字）：**量化器 > loader 合成器 > 擬合**。
- 量化器：無結構的懲罰就吃掉門檻的 71～84%；加上公開等級的結構量時懲罰是門檻的 1.8 倍。
- loader：結構相同（秩合計 385）時我們 3,580～3,622、公開 3,220，差 11%（cost 5.6%），而且這個差和誤差無關。
- 擬合：連續 0.0137 已經和公開表放鬆後的 0.0132 差不多；連續誤差平方只佔門檻的 47%。

### 5. 加欄 + 慢排程：brot 7 的 error_2 第一次過門檻，但一體 word 卡住（2026-12-15 11:40～12:31）

| 形狀 | 連續 error_2（官方 dfthc_math／fit 複核） | 量化（12 階段 × 8000 步）→ 座標下降 | 懲罰 | build |
|---|---:|---:|---:|---|
| C=50（`chain_c50L.sh`） | 0.013606 | 0.020516 → 0.020325 | 2.28e-4 | 沒過（error_2 > 0.02） |
| C=55（`chain_c55L.sh`，補 5 欄 + GPU 擬合 6 分鐘） | 0.012762 | 0.019489 → **0.019291** | 2.09e-4 | **失敗在 error_1** |

- C=55 的二體部分已經在門檻內（0.019291），但一體 word：直接捨入 0.16，保奇偶座標下降後 0.030～0.037；
  `finish.py` 的 refine 為了壓 error_1 把 E_gap 推到 12（lambda_eff 83），`build.py` 的 land 也找不到可行點。
  brot 8 時一體座標下降後是 0.011，所以沒事；brot 7 的一體 word 是目前擋住「brot 7 自製提交」的最後一關。
- `finish.py` 新加的「一體分階段捨入」（`onebody_words(staged=True)`，預設關閉；上面的結果都是關閉時跑的）試了一次沒有幫上忙（座標下降後仍 0.030），還沒查原因（可能每階段的最佳化沒收斂）。
- 若一體能過，C=55 的 cost（loader 4,034／趟、lambda_eff 約 46.88）估計約 291.8M；C=50 約 284.2M。

下一步建議：一體 word 照 ThemBones `chem_own_onebody.py` 的做法（分階段捨入 + 每列多步精確座標下降，他們量到 9.6 mHa）重做，
再接 `out/e2e/L55_w0_cdh.npz` 跑 `run_point.sh`；這樣 brot 7 的第一份自製提交（約 292M）就有了。
