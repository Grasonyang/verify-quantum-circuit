> 2026-12-11 研究 agent 寫的報告（原本在 `results/research-2026-12-11/`，那裡不進 git，所以複製一份到這裡）。
> 文中 `/tmp/claude-1000/...` 是暫存區的試跑檔，重開機可能消失；要保留的東西會另開票搬進 repo。

# dfthcsos（化學題）公開產生器研究：公開最佳解怎麼來的、我們還能做什麼

日期：2026-12-11。範圍：只讀公開資料集與小規模試跑，沒有改 repo 的程式、沒有 commit。
試跑的程式與輸出都在 `/tmp/claude-1000/s/074705001606/scratchpad/chem-runs/`（重開機可能會被清掉）。

## 白話摘要

**公開最佳的 loader（每趟 3,220 Toffoli）不是哪一個產生器做的，而是 Kaggle 上好幾個人接力手工搜出來的。**
這組 angle word 從 maoxin123、goodpjw2008、Aaron Flouro、maoxin123（第 5 版）一路傳下來，每個人針對**這一份固定的 word 表**
一個 loader、一個 loader 地搜尋（goodpjw2008 寫明一個 loader 在 GPU 上搜了約 3 小時），把每個 loader 再壓 1～8 個 Toffoli。
搜尋程式本身沒有公開（notebook 只放搜好的結果和重建電路的小程式），所以**沒辦法拿它來替我們的新 word 產生 loader**。

公開資料集裡能用在任意 word 上的 loader 編譯器只有 ThemBones 的 `chem_loaders_compile.py`（通用版）。我把它複製出來，在 brot 7 下試：

| word 表 | ThemBones 通用編譯器（一趟） | 我們的編譯器（一趟） | 公開 loader |
|---|---:|---:|---:|
| 公開 word | 3,615 | 3,609 | 3,220 |
| 我們的新 word（F4，error_2 0.01944） | 4,391 | 4,502 | — |
| 同一份新 word，**只做精確的 gauge 轉換**（向量完全不變） | **3,965** | **4,012** | — |

所以通用編譯器和我們的差不多，都比公開的貴約 12%。

**我們跟公開 word 差在哪：公開 word 帶兩種「讓 loader 變便宜的結構」，我們的量化把它們打掉了。**

1. **bit6 xor bit5 是固定的 low 位址乘積**（每個 word 欄都是 l0·l1 之類的函數）。這是一種 gauge 選擇：把角度加 π
   再把上游的角度取負號，解出來的向量完全一樣（最多差一個整體正負號）。我們的座標下降讓約 950 個 word（F4）的 bit6 xor bit5 跟型樣不符，
   這個結構就壞了。**好消息：它可以事後免費修回來**（下面「試跑 2」：4,391 → 3,965，向量偏差 7e-16）。
2. **同一組內相鄰 batch 的 bit 0 差（delta）是「可分離」的**：bit0(batch k) xor bit0(batch k−1) = f(low 位址) + g(high 位址)，
   在 batch 2、3、4、6、8、9、10、12、13、14 都成立（組是 {1–4}、{5,6}、{7–10}、{11–14}）。這讓這 10 個 loader
   每個少 6～7 個要算的輸出位元（30 → 23～24）。這個結構**改變了 word 的值**，只能在量化時就保住（ThemBones 的
   rounding 工具有專門的做法：凍結時依前一個 word 決定奇偶、可在組內重排向量的位址）。

**有沒有比我們更便宜的公開化學解？** 有一個，但差距可以忽略：ozertuu 的「33.63200 SOTA Apex」notebook 宣稱
244,111,283.61（lambda_eff 46.8623783，同一組 3,220 loader），比我們的 244,112,066.19 低 0.0003%。
它來自 goodpjw2008 第 12 版「把權重 refit 到很緊的餘量」（餘量約 4e-11，我們用 1e-6）。除此之外沒有任何資料集比我們便宜：
ThemBones 258.5M、Syed 295.0M、leotang09（T7421）估約 321M。
我用同樣的做法把我們的餘量從 1e-6 收到 1e-8：**244,111,148.21，官方驗證兩個 salt 都 PASS**，比公開那份還低 135。

**結論：**

- 在現在的形狀與公開 word 上，剩下的槓桿只有「權重餘量」（上面那 −918，分數約 +0.00004）和「每個 loader 再少幾個 Toffoli」
  （社群已經用 GPU 搜到邊緣，一個 Toffoli 只值 −0.0155%）。
- **任何改 word 的路線（新形狀、新量化）都要先付一筆 loader 稅**：通用編譯器即使把結構全保住也只到約 3,615，比公開 3,220 貴，
  cost 約 +6.1%；不保住 bit 0 關係是 +11.6%。所以新形狀至少要省 6% 以上才划算，而 #9 列出的候選（(8,127,45) −6.0%、(9,111,45) −6.5%）剛好在打平線上。
- brot 6 本來看起來最有希望（公開等級 loader 可 −7.2%），但**試跑顯示 6 位元量化差太多**：凍結最敏感的 5% 角度 error_2 就從 0.018 跳到 0.059，
  全部凍結＋座標下降 0.060，離 0.020 差 3 倍（試跑 5）。不建議再投入，除非之後有 GPU 從頭帶 6 位元格點訓練的條件。
- 所以最有價值的下一步是兩個「讓改 word 不再吃虧」的基礎工作：(1) 量化時保住 loader 結構（regauge 已證明免費 −426～−490），
  (2) 更強的 loader 合成（把稅從 +6% 壓低）；之後才值得在 GPU 上重測便宜形狀（第 5 節）。

---

## 1. 問題 1：公開最佳的 word 與 loader 是誰做的、怎麼做的、能不能拿來用

### 1.1 來源（接力鏈）

`ozertuu-quantum-sim-linalg-cache/dfthcsos/` 只是快取，沒有產生器。把它和 notebook 文字對起來（都在
`results/analysis-2026-12-09/intel/txt/` 與 `/tmp/claude-1000/s/074705001606/scratchpad/nb/`）：

| 版本 | 一趟 Toffoli | 誰、做了什麼 | 出處 |
|---|---:|---|---|
| maoxin123 早期 | 3,357 | word 表與 15 個 loader | goodpjw2008 notebook 的表 |
| goodpjw2008 v47–v50 | 3,304 | 「dead word block synthesis」：2,400 個 dead word（旋轉振幅為 0 的軌域，值隨便填）當自由位元，plant 低秩元素、讓 block 2 的某一欄歸零；一個 loader（batch 4）在 GPU 上用 three-list search 搜約 3 小時。也做「word descent」：改 live word 但保住每個位址的 0 型樣與 loader 的位元關係，再重搜 loader | `intel/txt/goodpjw2008_qcc-shorter-chemistry-loaders-lb-33-62285.txt` |
| Aaron Flouro bundle | 3,225 | 自己的表（H2 rank 45）+ 15 個 loader，「re-implement the dead-word block synthesis and extend it」 | 同上 v49 段落 |
| maoxin123 v3–v5 | 3,224 → 3,220 | group 開頭的 loader（k = 0、1、5、7、11）用 lb = 3 的「u1-only rank-constrained GF(2) nullspace cascade（P = 95）」各少 1；k = 2「control-bracketing」；改了 743 + 1,741 個 word | `scratchpad/nb/maoxin123_qcc-33-632-3-220-ccx-chemistry-loader/` |
| goodpjw2008 v12 / ozertuu 33.63200 | 3,220 | 只 refit 權重到極緊餘量：lambda_eff 46.8623783，cost 244,111,283.61 | `scratchpad/nb/goodpjw2008_qcc-past-the-one-norm-kink-lb-33-63200/`、`.../ozertuu_google-quantum-ai-vqcc-33-63200-sota-apex/` |

各 loader（maoxin123 v5）：k=0 244、1 239、2 205、3 200、4 205、5 239、6 205、7 239、8 205、9 199、10 199、11 238、12 205、13 199、14 199。

### 1.2 能不能拿它的合成程式替我們的新 word 產生 loader？

**不能直接用。** 原因：

- 3,220 的搜尋程式沒有公開，notebook 只內嵌搜好的電路（`build_loader`、`read_loader` 之類從 plan 重建的小函式）。
- 它們是針對**一份固定 word 表**的逐 loader 搜尋，還用到 dead word 的值當自由度；word 一改，相關的兩個 loader 都要重搜（goodpjw2008 v47：改 batch 3、4 的 40 個 live word，重解 loader 3、4、5，其中 loader 4 搜了約 3 小時，前三次還失敗）。

**能用的是 ThemBones 的通用編譯器**（`danishlynxthembones-vqcc-thembones-milestone-generators/chem/tools/chem_loaders_compile.py` + `chem_loaders_core.py`，Apache-2.0）：

- 方法和我們的一樣（先快取 low / high 單項式、carrier、乘積 `(A1(h)+y2(l))(A2(h)+y1(l))` 用 CX 扇出），多了「把輸出位元換成適合 code 的基底」與兩種引擎（blocks / groups）取便宜的。
- 純 numpy、只算價錢時不需要 kickmix；一份表 1～8 秒（`price` 模式），比我們的 5 分鐘快很多，**很適合放進量化迴圈當「loader 代價」**。
- 它預設 brot 8；設 `core.BROT = 7` 就能用（ThemBones 自己的 `chem_c4_build.py` 也是這樣設）。
- 試跑結果見上面的表：公開 word 3,615（effort 4）／3,620（effort 8）／3,665（effort 1、只用 blocks），和我們的 3,609 一樣水準。

ThemBones 還有更強的 C4 引擎（`chem_c4_build.py`：placed-kill + TieKill + 68-AND 快取），但它綁著自己的表的「relations」（`chem/table/rel_final.txt` 的 63 條 GF(2) 關係）與 plan，要先在量化時就放進這些關係。ThemBones 用它在自己的表上做到 3,468／趟（k0 263、group 開頭約 250、其他 217～223；`chem/record/c4_t11r10ag2caa_g_SOURCE.txt`），port 在 20 核上跑約 3 小時。

### 1.3 公開 word 的兩種結構（試跑量出來的）

用 ThemBones 的 `analyze()` 拆每個 loader 要算的輸出位元（程式：`chem-runs/tb-compile/probe*.py`）：

| loader | 公開 word：carrier（bit6 xor bit5）／要算的輸出 | 我們的 F4 word：carrier／要算的輸出 |
|---|---|---|
| k = 0 | 0／30 | 0／31 |
| group 開頭 k = 1、5、7、11 | 5／30 | 0～3／32～35 |
| 其他 k = 2、3、4、6、8、9、10、12、13、14 | 5／23～24 | 0～2／33～35 |

- **carrier**：公開表 75 欄的 bit6 xor bit5 全是純 low 函數（5 種型樣，例如 `0001000100010001` = l0·l1），而且相鄰 batch 一樣，
  所以那個位元不用載入，還順便提供一個快取好的 low 單項式（infra 80 → 75）。
- **bit 0 的可分離關係**：在上表「其他」的 10 個 loader，每個 word 的 bit 0 delta 在 76 個完整 block 上**全部**可分離（0 個違反），
  group 開頭全部不可分離（75/76 個違反）。它讓每個 loader 少 5 個輸出，k = 3 之類再多 1～2 個（bit 1 的關係）。
  它不是 leotang09 的「bit 0 在 block 內是 affine」那種 code（每欄檢查都只有 1～2 個 block 符合）。

## 2. 問題 2：它們的量化／訓練流程，我們沒試過的技巧

### 2.1 leotang09（T7421）＝ marculera 的 dfthc_refit 管線（`leotang09-.../msrc/`、`chem/recipe.json`）

成果：形狀 (9,130,46)、brot 8，loader 每個 288～302（ThemBones 引擎重編），一趟約 4,376 → 用 `costs.py` 估 T 15,997、Q 428、cost 約 3.21 億，比我們差很多；但方法值得看。

| 步驟 | 做法 | 規模 |
|---|---|---|
| seed（`chem/fit.py`） | 對位移後的兩體張量做 pivoted Cholesky 得 R·C 片葉子 → balanced k-means（200 個起點）分 R 組 → 每組用 simultaneous OMP 從葉子的特徵向量挑 B 個共用向量 → 最小平方解權重 | |
| 連續 fit（`lbfgs_fit.py`、`chem/cfit.py`、`msrc/fastfit.py`） | error_2 寫成 pair 空間的 `‖sqrt(m mᵀ)·(AᵀA − T)‖`，A[(r,c),p] = Σ_b w u_i u_j；目標加 κ·D(w)（κ = 2e-5，D 是每欄 (Σ\|w\|)² − (Σw)²，逼 w 同號）；optax L-BFGS 在 GPU 上 jit 成 chunk 跑，float64 | CPU 2 萬步 + GPU **20 萬步**；(9,143,46) 到 11.33 mHa |
| 刪向量（prune） | 每組留 \|w\|·\|u\|² 最大的 132 個 → 再 fit 20 萬步（12.43 mHa）→ 留 130 → 20 萬步（12.56 mHa） | 每次 20 萬步 |
| 量化（`msrc/quantize.py`） | 逐步凍結：每階段用隨機探針估 diag(JᵀJ)（Gauss–Newton 曲率 c），**害處 = 2·g·d + c·d²**（g = Jᵀe 一階項，d = 捨入位移），`--smart` 在 floor／ceil 中挑害處小的；凍結害處最大的一批，其餘角度 + w 用 L-BFGS（8,000 步）重擬，凍結超過 40% 後改 Adam；**31 個階段**（每階段 2%～4%） | 8 位元的 rounding 代價約 +7 mHa（12.56 → 19.58） |
| coded low bits（`--coded 3-14`） | batch 3–14 的 word，bit 0 在每個 16 位址 block 上限定是 low 位址的 affine 函數（32 種型樣，凍結時鎖定 block 的型樣） | loader 便宜一些 |
| 之後 | `refine.py`（offset、欄旋轉）、`refit_weights.py`、`build.py --qrom tensor`，再用 ThemBones 引擎重編 loader | |

### 2.2 ThemBones（`danishlynxthembones-.../chem/tools/`，257 個工具）

成果：(9,127,46,7)，lambda_eff 46.9336，loader 3,468～3,550／趟，cost 258.5M（`chem/table/vall_c.json`）。
fit 是 GPU race（JAX），表的步驟約 4 小時，loader port 20 核約 3 小時。值得注意的技巧：

| 技巧 | 檔案 | 說明 |
|---|---|---|
| 精確 gauge 轉換 | `chem_loaders_gauge.py` | word g 加半圈（brot 7 是 +64），再把建立父節點的那條邊和更早從父節點出去的邊取負號，向量不變。用來把 carrier 修回來、或搜更便宜的 loader |
| 凍結時依奇偶決定 word（wires） | `r50_chem_lbl_round.py`、`chem_wr7_round.py`、`chem_rk7_round.py` | 「a wire word whose parity its row's earlier words already decide takes the nearest word of that parity」；可推廣到 bit 0、1 與一般 GF(2) 關係（RelRank） |
| **組內重排向量的位址** | 同上（DynChain） | 同一個 r 組的 B 個向量順序可任意交換（w 跟著換，誤差不變），凍結時才決定每個向量放哪個位址，讓位元型樣湊得上 code |
| RM(1,4) coset code | `r49_chem_free_rp_round.py`、`chem_cd7_round.py` | 每個 block、每個 slot，所有 coded 欄的 bit 0 型樣落在 RM(1,4) 的同一個 coset，這樣相鄰兩欄的 delta 在 block 內是 affine |
| rounding-aware descent（`--aware EPS`） | `chem_own_round7a.py` → `r48_chem_q7c_round.py` | 每個自由角度在 ±EPS·d（d 為半格內的隨機數）各評估一次取平均，等於在目標加上「沿著之後要捨入的方向的曲率」懲罰，讓連續解停在對捨入不敏感的地方 |
| twin pairs（antithetic split copies） | 同上 | 一個向量拆兩列（權重 p·w、(1−p)·w），兩列各捨入，平均起來解析度變細；但要多用列，不適合縮小形狀 |
| GPU fit 的刪減 | `chem_factor_fit.py` | `dropb:k`／`dropc:k`：用「單獨拿掉造成的 error_2² 精確增量」排序，先把權重淡出（×0.5、×0.2，各跑一段 L-BFGS）再刪；`addc:k` 加欄 |
| 一體 word 也帶結構 | `chem_t10_obcar.py` 等 | 一體 word 也在 carrier 形式下捨入（63 條關係），error_1 才到 22.6 mHa，再交替 refit |

### 2.3 和我們已做過的比較（我們沒試過的打 ✱）

| 項目 | 我們（README #10、#44、#45） | 公開 |
|---|---|---|
| 連續 fit 步數 | CPU L-BFGS-B 3,000～8,500 步（0.16 秒／步） | ✱ GPU L-BFGS **20 萬步**（每次刪減後再 20 萬步） |
| 起點 | 公開 word 或 FCIDUMP 的 DF 特徵分解 | ✱ pivoted Cholesky + k-means 分組 + OMP 挑共用向量 |
| 縮 B | 直接刪向量、只擬 w（0.1986） | ✱ 先在大 B 上 fit，按 \|w\|\|u\|² 或精確 error_2² 增量刪，淡出再刪，每刪一次長時間重擬 |
| 凍結順序 | (振幅 × 權重)²，9 階段，每階段 300～600 步 | ✱ GN 曲率 × 捨入位移² + 一階項、floor／ceil 二選一；31 階段、每階段 8,000 步 |
| 連續解對捨入的敏感度 | 沒有處理 | ✱ rounding-aware descent（±EPS 平均） |
| loader 結構 | 量化後才發現結構壞了（4,502） | ✱ 凍結時依奇偶選 word、coset code、✱ 組內重排位址、✱ gauge 修 carrier |
| 權重 refit 的餘量 | 1e-6 | goodpjw2008 v12：約 4e-11（maoxin123 量過 1 執行緒 vs 4 執行緒 OpenBLAS 漂移 2e-16） |

## 3. 問題 3：資料集裡有沒有比 244,112,066 更便宜的化學解

| 來源 | T | Q | lambda_eff | cost | 對我們 |
|---|---:|---:|---:|---:|---:|
| **ozertuu 33.63200 SOTA Apex**（goodpjw2008 v12 的權重） | 12,862 | 405 | 46.8623783353 | **244,111,283.61** | **−782.58（−0.0003%）** |
| 我們（`tools/dfthcsos/build.py`） | 12,862 | 405 | 46.8625285690 | 244,112,066.19 | 0 |
| 我們，`--margin 1e-8`（本次試跑，官方驗證 2 salt PASS） | 12,862 | 405 | 46.8623523414 | 244,111,148.21 | −917.98 |
| ozertuu 資料集內的 npz（b324f7ea，maoxin123 v5） | 12,862 | 405 | 46.8630218934 | 244,114,635.98 | +0.001% |
| goodpjw2008 v11 等（舊 loader 3,223） | 12,868 | 405 | 46.8614902 | 244,220,530.55 | +0.04% |
| ThemBones s108（`chem/table/vall_c.json`） | 13,600 | 405 | 46.9336 | 258,510,304 | +5.9% |
| Syed Asad Ali v17 | 14,718 | 427 | 46.9413 | 295,006,519 | +20.8% |
| leotang09 T7421 c130b（brot 8，我用 `costs.py` 估） | 15,997 | 428 | 約 46.87（假設） | 約 321,000,000 | 約 +31% |

- manwithacat 的資料集只有 dqi 與 invsqrt，沒有化學。mliston 的化學是 ThemBones 的副本加 Michael Rustad 的 `gauge.py`。
- 唯一更便宜的那份，差別全在權重 refit 的餘量（不是電路），換算分數約 +0.00004，風險是 Kaggle 的 x86 BLAS 漂移。

## 4. 試跑紀錄

所有程式在 `/tmp/claude-1000/s/074705001606/scratchpad/chem-runs/`，用 `.venv/bin/python -I`，公開程式先複製到 `tb-compile/code/`。

### 試跑 1：ThemBones 通用編譯器（brot 7）

```bash
D=/tmp/claude-1000/s/074705001606/scratchpad/chem-runs/tb-compile
.venv/bin/python -I $D/price7.py $D/code <npz> --effort 4 --workers 3      # 每份 3～8 秒、< 100 MB
```

| 表 | effort | 一趟 | 各 loader |
|---|---:|---:|---|
| 公開 word | 1（blocks、1 worker） | 3,665 | 269, 264, 237, 231, 237, 264, 237, 264, 237, 231, 231, 264, 237, 231, 231 |
| 公開 word | 4 | 3,615 | 269, 264, 231, 226, 230, 264, 230, 264, 230, 229, 229, 264, 230, 229, 226 |
| 公開 word | 8 | 3,620 | |
| F4 word（#45 的 0.01944 解，官方驗證 PASS） | 4 | 4,391 | 273, 271, 284, 291, 291, 292, 299 × 9 左右 |
| F4 word **regauge 後** | 4 | **3,965** | 269, 264 × 14 |

### 試跑 2：精確 regauge（`tb-compile/regauge.py`，我們自己寫的）

把每一欄的 bit6 xor bit5 改成公開表那一欄的 low 型樣：由最後一個 word 往前，對不符合的列做 ThemBones 的 flip（+64，
再把建立父節點的邊與更早從父節點出去的邊取負號）。因為 flip 只動到編號更小的 word，從後往前一次掃完就全部符合。

- 950 次 flip，解碼向量最大偏差 7.2e-16（逐列容許正負號），bit 0 一個都沒變（取負號不改奇偶）。
- 所以 error_1、error_2、E_gap、lambda_eff 都不變，loader 便宜 426／趟（ThemBones 編譯器）。
- 我們自己的編譯器在 regauge 後（`loader_compile.py --tries 8 --block-tries 4`，約 6 分鐘）：**4,502 → 4,012**，官方模擬檢查通過；
  每個 loader 都回到「kernel 5」（266～268，k = 0 是 272）。
- #45 的另一份 F6（error_2 0.01938）也一樣：ThemBones 編譯器 4,431 → 3,965（1,546 次 flip、偏差 7.2e-16）。

### 試跑 3：brot 6 的 loader 價錢（把 brot 7 的表右移一位當代理）

| 表 | 一趟（ThemBones，effort 4） |
|---|---:|
| 公開 word >> 1 | 3,470 |
| F4 regauge >> 1 | 3,530 |

右移後原本的 bit 0 關係沒了（新的 bit 0 是舊的 bit 1），所以 3,530 是「沒有 bit 0 關係」的價錢；
有關係時估計每個非 group 開頭 loader 再少約 30，約 3,200。用 `costs.py`（lambda_eff 46.8625）：

| (9,127,45,brot) | loader 一趟 | T | Q | cost | 對 244,112,066 |
|---|---:|---:|---:|---:|---:|
| brot 7、新 word、無結構 | 3,965（regauge 後） | 14,352 | 405 | 272.4M | +11.6% |
| brot 7、新 word、結構全保住（≈ 公開 word 的通用價） | 3,615 | 13,652 | 405 | 259.1M | +6.1% |
| brot 6、通用編譯器、無 bit 0 關係 | 3,530 | 13,182 | 400 | 247.1M | +1.2% |
| brot 6、通用編譯器、有 bit 0 關係（估） | 約 3,200 | 12,522 | 400 | 234.7M | **−3.8%** |
| brot 6、公開等級 loader（README 的 sqrt 估計） | 2,981 | 12,084 | 400 | 226.5M | **−7.2%** |

### 試跑 4：我們的編譯器吃 regauge 後的 word

見試跑 2：4,502 → 4,012（`chem-runs/ours-F4g/`，log 在 `chem-runs/ours-F4g.log`）。

### 試跑 5：brot 6 的短版量化（CPU，我們的 `quantize.py freeze`，約 10 分鐘）

```bash
.venv/bin/python tools/dfthcsos/quantize.py freeze --brot 6 --start <scratch>/t10/alt45.npz --order sensitive \
    --fracs 0.05,0.1,0.2,0.35,0.5,0.7,1.0 --iters 200 --steps 1,2 --reps 4 --sweeps 3 --out <scratch>/chem-runs/b6freeze/q6.npz
```

| 凍結比例 | brot 6 的 error_2 | brot 7 對照（同設定） | #45 的 brot 7（每階段 300 步、9 階段） |
|---:|---:|---:|---:|
| 0（連續起點 alt45） | 0.017953 | 0.017953 | 0.017953 |
| 0.05 | **0.059441** | 0.017480 | 0.017182 |
| 0.10 | 0.057725 | | 0.017566 |
| 0.35 | 0.060814 | | |
| 1.00 | 0.060901 | | 0.01967 |
| + 3 輪格點座標下降 | 0.060279 | | 0.01944（25 輪） |

直接四捨五入（不凍結、只擬 w 1,500 步，`chem-runs/round6/r.py`）：brot 7 0.02553；brot 6 **0.366**（14 倍；README #9 用公開 word 右移一位得 0.42，同一量級）。

讀法：在 brot 6，**只凍結最敏感的 5% 角度 error_2 就跳到 0.059**，之後再凍結剩下 95% 幾乎不再變差。
也就是說 6 位元的瓶頸是少數「很敏感」的角度（最大振幅、最重的向量）：它們的格點間距變成 2 倍後，誤差無法被其他角度補償。
這和 7 位元完全不同（7 位元凍結 5% 時 error_2 反而下降）。在 CPU 上這條路離 0.020 差 3 倍，
**brot 6 在現在的分解上看起來不可行**；除非 GPU 上帶著 6 位元格點從頭訓練（讓敏感角度一開始就落在格點上），否則不值得投入。
這把原本排第一的 brot 6 降級（見第 5 節）。

### GPU 速度（GB10，torch，隨機資料，只量 error_2 型的值 + 梯度）

`chem-runs/bench/bench.py`：(9,127,45)、pair 空間 2,926 維：float32 **4.9 ms**／次、float64 **53 ms**／次，GPU 記憶體 < 0.3 GB。
我們 CPU 是 160 ms／步，所以 float32 快約 30 倍：20 萬步約 16～30 分鐘（float64 約 3 小時）。
注意：error_2² 用「大數相減」的寫法在 float32 會失準（‖T‖² ≈ 148，error_2² ≈ 4e-4），要直接算殘差矩陣，或在最後幾千步換 float64。

## 5. 問題 4：建議的實驗（按期望收益排序）

> 本機 GB10 規則：GPU 一次配置 ≤ 20 GiB（下面的都 < 2 GB）；跑之前 `free -g` 留 16 GB 以上。
> 下面沒有「配置到失敗」的步驟，都可以在本機跑；要多個起點平行跑時建議放租用機器。
> 收益都是 cost 的相對變化；「期望」= 可能的收益 × 成功機率的粗估。

### 實驗 1（確定、極小、已做完）：權重 refit 的餘量收到 1e-8

- **指令**：`.venv/bin/python tools/dfthcsos/build.py --out <資料夾> --margin 1e-8`（約 30 秒、1 GB），再 `scripts/verify.sh dfthcsos <資料夾>`（加 `--salt alt-salt-1` 再跑一次）。
- **結果**：lambda_eff 46.8623523414、**cost 244,111,148.21**，兩個 salt 都 PASS；比目前 −917.98（−0.0004%），比公開最便宜的 244,111,283.61 低 135。
  輸出在 `/tmp/claude-1000/s/074705001606/scratchpad/chem-runs/margin1e-8/`。
- **風險**：Kaggle 是 x86 BLAS。maoxin123 量到 1 vs 4 執行緒 OpenBLAS 的漂移 2e-16，1e-8 大它 7 個數量級；公開那份用的是約 4e-11 也在 Kaggle 上計分。分數只多約 +0.00004，要不要換看你對 FAIL 的容忍度。

### 實驗 2（基礎工作，CPU，約半天）：量化時保住 loader 結構

- **目標**：任何新 word 表的 loader 回到「公開 word 的通用價」約 3,615（現在 4,391～4,502）。這是實驗 3、4 的前提，單獨做不會讓現形狀變便宜。
- **做法**：
  (a) 量化結束一律跑 `chem-runs/tb-compile/regauge.py`（已驗證：精確、免費，4,391 → 3,965；我們的編譯器 4,502 → 4,012）；
  (b) `quantize.py` 的 freeze／cd 對 batch 2、3、4、6、8、9、10、12、13、14 的欄，凍結時依「前一個 batch 同列同 j 的 word」決定奇偶，
      cd 只接受 ±2 或「同一列同一個 j 在整組 batch 一起 ±1」（ThemBones `r50_chem_lbl_round.py` 的 wire 做法）；可加組內重排向量位址（DynChain）多一點自由度；
  (c) 用 ThemBones `chem_loaders_compile.price_table(words, effort=1, engine="blocks")`（約 1 秒）當 loader 代價檢查。
- **驗收**：#45 的 alt45 → 新量化，error_2 谷底仍 ≤ 0.0195，ThemBones 編譯器 ≤ 3,650。

### 實驗 3（最大槓桿，但難）：更強的 loader 合成，把「改 word 的稅」從 +6% 壓下去

- **目標**：在有結構的新 word 上，一趟從約 3,615 壓到 3,450 以下（ThemBones C4 引擎在他們的表上 3,468）。每少 100／趟 ≈ −1.55%。
- **做法**：先試 ThemBones 的 `chem_c4_build.py`（placed-kill + TieKill + 68-AND 快取；leotang09 的 `chem/tb_loaders.py` 示範了怎麼在別人的表上用它，要改 4 行：BROT、沒有 wired block 時的分支）；
  再參考 goodpjw2008 的 dead-word 技巧（2,400 個 dead word 是自由位元，可 plant 低秩元素、讓某欄歸零）。
- **資源**：ThemBones 的 port 在 20 核上跑約 3 小時；CPU 即可。成功機率中等偏低（公開鏈花了數週）。

### 實驗 4（GPU，視 2、3 的結果再做）：長時間連續 fit + 精確刪減，重測便宜形狀

- **目標**：(8,127,45)、(9,111,45)（#9 估 −6.0%／−6.5%）、(9,127,42)（−1.9%）的連續谷底到底多低；之前只有 CPU 7,000 步、還在降。
- **做法**：torch float32 實作 leotang09 的 packed-pair error_2 + κ·D(w)，L-BFGS 20 萬步（實測 4.9 ms／次，約 30 分鐘；最後換 float64 收尾）；
  縮形狀用 ThemBones `chem_factor_fit.py` 的 `dropb`／`dropc`（精確 error_2² 增量排序、淡出再刪），每刪一次重擬。起點用公開解。
- **門檻**：連續谷底 ≤ 約 0.0165 才值得量化（7 位元量化代價約 +0.0015～0.002）。之後用實驗 2 的量化、實驗 3 的 loader。
- **淨收益**：形狀省的 % 減掉 loader 稅（目前 +6.1%，做完實驗 3 可能 +3～4%）。以現在的稅，(8,127,45)、(9,111,45) 只會打平。

### 實驗 5（不建議）：brot 6、或在公開 word 上再搜 loader

- **brot 6**：試跑 5 顯示 6 位元凍結 5% 就 0.059、全部 0.060，離 0.020 差 3 倍；直接四捨五入 0.366。除非之後有 GPU 從頭帶 6 位元格點的量化訓練，不值得做。
- **再搜公開 word 的 loader**：每少 1 個 Toffoli／趟 = −0.0155%；社群已用 GPU 每個 loader 搜數小時到 3,220，演算法沒公開。

## 6. 檔案與出處索引

- 公開 loader 的歷史：`results/analysis-2026-12-09/intel/txt/goodpjw2008_qcc-shorter-chemistry-loaders-lb-33-62285.txt`、
  `maoxin123_qcc-33-625-3-224-ccx-chemistry-loader.txt`；`/tmp/claude-1000/s/074705001606/scratchpad/nb/maoxin123_qcc-33-632-3-220-ccx-chemistry-loader/`、
  `.../goodpjw2008_qcc-past-the-one-norm-kink-lb-33-63200/`、`.../ozertuu_google-quantum-ai-vqcc-33-63200-sota-apex/`
- ThemBones：`~/.datasets/vqcc-public/danishlynxthembones-vqcc-thembones-milestone-generators/README.md`（Chemistry 段）、`chem/table/vall_c.json`、`chem/table/fin.log`、`chem/record/c4_t11r10ag2caa_g_SOURCE.txt`、`chem/tools/chem_loaders_compile.py`、`chem_loaders_core.py`、`chem_loaders_gauge.py`、`r48_chem_q7c_round.py`、`chem_wr7_round.py`、`chem_factor_fit.py`
- leotang09：`~/.datasets/vqcc-public/leotang09-vqcc-t7421-eligible-generators/NOTICE`、`chem/recipe.json`、`chem/pipe.sh`、`chem/round.sh`、`chem/cfit.py`、`chem/fit.py`、`chem/tb_loaders.py`、`msrc/quantize.py`、`msrc/fastfit.py`、`msrc/tensorqrom.py`
- Syed：`~/.datasets/vqcc-public/syed3000-vqcc-own-circuit-portfolio/README.md`、`dfthcsos_generator/dfthcsos_generator/COMPARISON.md`
- 我們的試跑：`/tmp/claude-1000/s/074705001606/scratchpad/chem-runs/`（`tb-compile/price7.py`、`priceb.py`、`regauge.py`、`probe*.py`、`mk6.py`、`data/*.json`；`bench/bench.py`；`b6freeze/`；`ours-F4g/`）
