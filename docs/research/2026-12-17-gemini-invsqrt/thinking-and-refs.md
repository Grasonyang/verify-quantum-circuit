# 1/√x 相位最佳化 Deep Research 思考路徑與核心文獻整理

- **研究主題**：核融合量子模擬中 $1/\sqrt{x}$ 相位施加（$e^{2\pi i / \sqrt{x}}$）之演算法突破與數學優化
- **目標基準**：Benchmark I（`arXiv:2610.23832`）— 三維網格點距平方 22-bit 離散整數輸入 $x \in [1, 3{,}133{,}452]$，相對誤差上限 $< 2^{-24}$
- **最佳化指標**：容錯量子電路時空綜合成本 $Q \times C$（峰值邏輯量子位元數 $Q$ × 等效 Toffoli 門成本 $C$，含 `Z_POW` 混合備用合成折算）

## 一、思考路徑與推演階段

### 階段 1：鎖定問題邊界與基線天花板
1. **確認物理背景與基準規格**：透過 PNAS 2024 慣性約束核融合阻滯本領模擬論文與 `arXiv:2610.23832`，確立基準 I 的嚴格數學邊界（22-bit 整數、相對誤差 $< 2^{-24}$、約 35 個小數位元內部精度）。
2. **還原公開基線成本**：基準實作透過雙位元移位將輸入歸一化至 $[1, 4)$，採用分段三次多項式（霍納法則）初猜搭配單步牛頓-拉弗森疊代，耗費 $Q = 260$、$C = 7{,}988$（7,735 Toffoli 門 + 37 個 `Z_POW` 旋轉門），綜合成本 $Q \times C = 2{,}076{,}880$（約 $2.08 \times 10^6$）。
3. **驗證既有典範的微調極限**：檢視 `arXiv:2612.20052`（LLM 結合 Tabu Search 直接微調既有分段多項式與牛頓法位元寬度），發現僅能獲得 6.6%–12.4% 改善，確認**必須跳脫「初猜＋單步牛頓法」框架，從數學公式與架構重構尋求數量級突破**。

### 階段 2：跨領域理論盤點與候選路線分流
1. **區間歸一化壓縮**：將輸入透過奇偶判定位元改為歸一化至 $[1, 2)$，相較於基準的 $[1, 4)$，每增加一階多項式可多獲得約 8.7 bits 精度收益（在 $[1, 2)$ 上單一 8 階多項式即不需分段便突破 $2^{-24}$）。
2. **四大演算法路線探索**：
   - **改良疊代路線**：Walczyk 偏差置中修正牛頓法（單步誤差降 2 倍、兩步降近 7 倍）；無除法三階收斂**殘差 Householder-3 展開** $y_0(1 + \frac{1}{2}\varepsilon + \frac{3}{8}\varepsilon^2)$（其中 $\varepsilon = 1 - x y_0^2$，配合 Chebyshev 優化係數僅需 8–10 bit 初猜與低位元平方器）；Ercegovac（2000）小乘法器歸一化泰勒級數法（ELMT）。
   - **無疊代分段低階多項式路線**：將 $[1, 2)$ 切分為 64–512 段，改採**中心化有號局部偏移 $u$** 的分段二次多項式 $c_0 + c_1 u + c_2 u^2$（256 段理論誤差僅為容許值的 0.077 倍，等效 27.69 bits），並評估兩層式非均勻區間切分（192 段可省 25% 查表）與 LLL 格基規約（`fpminimax`）離散係數最佳化。
   - **多分表與相位可加性路線**：借鏡 de Dinechin / Desrentes 的 ILP 多分表，利用目標僅為施加相位 $e^{2\pi i / \sqrt{x}}$ 的**相位指數可加性**，將各項拆開分階段執行相位踢回並即時反運算回收量子位元。
   - **初步淘汰路線**：Zolotarev 有理逼近雖幾何收斂快，但可逆除法代價與 $1/\sqrt{x}$ 本身同等昂貴；雙曲 CORDIC 與 BKM 在 24-bit 精度下移位累加深度與位元寬度開銷過大。

### 階段 3：全網格 3,133,452 點定點模擬與五次關鍵修正
在覆蓋全部 $3{,}133{,}452$ 個 22-bit 離散整數點的精確定點模擬與誠實物理計價模型校準（與基準誤差 $< 2\%$）過程中，出現五個決定最終設計的轉折點：

1. **截斷負向偏差與重擬合修正**
   - **問題**：常規 `floor`/truncation 會累積系統性負向偏差（每次達 1 ulp），導致理論上足夠寬的組態（如 256 段 27-17-9）在全整數域實測超標。
   - **修正**：導入定點四捨五入偏差補償與離散極小極大重擬合（`fpminimax` 思路），成功在嚴格通關下壓縮位元寬度。
2. **無符號代數分解與粗表安全邊界**
   - **發現**：因係數符號恆定且 $C_0 \in [0.5, 1.0]$ 高位恆為 1、內層括號 $(|C_1| - C_2 u) > 0$，可將多項式改寫為無符號形式 $P(u) = C_0 - u(|C_1| - C_2 u)$，全面省去符號位元與恆常高位。
   - **修正**：減法結構會反轉截斷偏差的符號，需同步調整偏差補償方向；此外實測證實 $C_2$ 跨 4–16 段共用會因曲率誤差失敗，安全壓縮極限為 $S=256 \to 128$ 段或 $S=512 \to 128$ 段。
3. **Radix-4 Booth 截斷乘法器的隱藏輔助位元陷阱**
   - **原本預期**：結合基數-4 布斯重編碼與測量式反計算（HMR），可將部分積成本由 $4.0 k_j$ 降至 $3.0 k_j$（省 15%–25% 乘法 Toffoli 門），一度預估可把 $Q \times C$ 壓至約 14.7 萬。
   - **誠實計價反轉**：計入真實進位輔助量子位元與兩組同時存活的暫存陣列後，峰值空間膨脹至 $Q = 117\text{–}133$，反而拉高 $Q \times C$。
   - **最終方案**：改採 **1 補數符號大小（1's-complement signed-magnitude）手算法**——僅用零 Toffoli 的 CX 閘做位元反轉，將 1 補數偏差直接吸收進係數表，省下 1 個乘數寬度位元與大量暫存空間。
4. **Gidney vs. Cuccaro 加法器的空間反超與混合策略**
   - **權衡**：在 256 段組態下，Gidney 加法器門數較低（$C = 1{,}581.5$）但需多佔 16 個進位輔助位元（$Q = 115$）；Cuccaro 單進位輔助加法器門數較高（$C = 1{,}799.5$）但將空間緊縮至 $Q = 99$，$Q \times C$ 反而更低（178,150）。
   - **優化**：拆解暫存器生命週期發現外層乘法期間有 12 個預留給 38-bit 桶形移位器的閒置位元，因此採用**混合式加法器架構**（窄部分積列用 Gidney 省門數、寬列用 Cuccaro 省空間）達成時空平衡。
5. **相位可加性拆分在 `kickmix` 門集下的交叉邊界**
   - **限制**：`kickmix` 基準僅允許古典可逆邏輯閘與對角 `Z_POW` 門，無法建立可重複使用的通用相位梯度疊加態。
   - **結果**：階段式相位拆分雖可將峰值空間下壓至 $Q = 75\text{–}89$，但重複 QROM、多次桶形移位與大量額外 `Z_POW` 使總門數升至 $C > 2{,}669$，反而不如單次移位的**流式就地霍納（Streaming In-Place Horner）**。相位拆分僅在硬體空間上限極嚴格、或通用容錯環境具備相位梯度態時才具優勢。

### 階段 4：跨演算法家族定量總結

| 演算法家族 | 代表架構 | 峰值 $Q$ | 等效門數 $C$ | $Q \times C$ 綜合表現（相對基線 $2.08 \times 10^6$） |
| :--- | :--- | :---: | :---: | :--- |
| 公開基線 | `[1, 4)` 分段三次初猜＋單步牛頓法 | 260 | 7,988 | $2{,}076{,}880$（1.0×） |
| 基準微調（`arXiv:2612.20052`） | LLM＋Tabu Search 重擬合位元寬度 | — | — | 改善約 6.6% – 12.4% |
| 改良疊代法（ELMT） | Ercegovac 乘法歸一化泰勒展開（64 段達標） | — | — | 約 4.3× 壓縮 |
| 改良疊代法（三階殘差） | 10-bit 初猜＋殘差 Householder-3 多項式 | — | — | 約 4.7× 壓縮 |
| 階段式相位拆分 | 利用相位可加性分 2–3 階段踢回並反運算 | 75 – 89 | > 2,669 | 空間極致，但受限於無相位梯度態 |
| 高段數低空間變體 | $S=512$ 中心化二次＋粗糙 $C_2$（128 段）早擦除 | ~86 | — | 近 11.8× 壓縮（最低空間帕雷托點） |
| **全域最優冠軍架構** | **中心化奇偶合併無符號分段二次（$S=256$）＋1 補數手算＋混合加法器** | **97** | **1,907.5** | **$185{,}023$（11.22× 壓縮）** |

## 二、核心參考文獻分類清單

### 1. 基準規格、競賽與 AI 驗證量子編譯
- **Khattar et al. (2026)** — [Leveraging verifiable structure in quantum circuits to find more efficient compilations with agentic AI (arXiv:2610.23832)](https://arxiv.org/abs/2610.23832)：定義 `kickmix` 框架、22-bit $1/\sqrt{x}$ 基準 I 與非互動式 fuzz 驗證器。
- **Google Quantum AI (Kaggle)** — [Verifiable Quantum Circuit Compilation Competition](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation)：官方基準與競賽頁面。
- **Longoni (2026)** — [Agentic AI Optimization of a Verifiable 1/√x Quantum Circuit (arXiv:2612.20052)](https://www.arxivdaily.com/papers/2612.20052)：以 LLM 結合 Tabu Search 微調基準電路的對照研究。
- **Shirobokov et al. (2026)** — [Discovering formally verified quantum programs with AI (arXiv:2611.09822)](https://arxiv.org/abs/2611.09822)：Google DeepMind 與 Quantum AI 透過 Lean 形式化驗證加速定點 `arcsin`（290×）與核融合阻滯本領模擬（11×）。
- **Rubin et al. (2024)** — [Quantum computation of stopping power for inertial fusion target design (PNAS 121(23) / arXiv:2308.12352)](https://www.pnas.org/doi/10.1073/pnas.2317772121)：核融合阻滯本領量子模擬之原始物理問題與資源估算。

### 2. 容錯量子算術、QROM 與門合成定價
- **Häner, Roetteler & Svore (2018)** — [Optimizing Quantum Circuits for Arithmetic (arXiv:1805.12445)](https://arxiv.org/abs/1805.12445)：量子分段多項式平行求值與可逆版《雷神之鎚 III》反平方根經典基線。
- **Gidney (2018)** — [Halving the cost of quantum addition (arXiv:1709.06648)](https://arxiv.org/abs/1709.06648)：臨時邏輯 AND、$4n$ T-count 加法器與零 T 門測量式反計算。
- **Gidney (2019)** — [Windowed quantum arithmetic (arXiv:1905.07682)](https://arxiv.org/abs/1905.07682)：窗口化乘法與測量式反計算查表（將反計算成本壓至 $2\sqrt{L}$ Toffoli）。
- **Babbush et al. (2018)** — [Encoding Electronic Spectra in Quantum Circuits with Linear T Complexity (arXiv:1805.03662)](https://arxiv.org/abs/1805.03662)：線性 T 複雜度基礎 QROM 查表架構。
- **Low, Kliuchnikov & Schaeffer (2024)** — [Trading T gates for dirty qubits in state preparation and unitary synthesis (arXiv:1812.00954)](https://arxiv.org/abs/1812.00954)：SelectSwap / QROAM 髒量子位元時空權衡框架。
- **Motlagh (2026)** — [Halving the cost of QROM again via dense encoding (arXiv:2610.02321)](https://arxiv.org/abs/2610.02321)：利用 Z/X 雙基底在單一 dirty qubit 儲存 2 bits，將 QROM 成本再砍半。
- **Kliuchnikov et al. (2023)** — [Shorter quantum circuits via single-qubit gate approximation (arXiv:2203.10064)](https://arxiv.org/abs/2203.10064)：混合備用合成（`Z_POW` 旋轉門非 Clifford 成本與相位餘裕折算公式來源）。
- **Welch et al. (2014)** — [Efficient Quantum Circuits for Diagonal Unitaries Without Ancillas (arXiv:1306.3991)](https://arxiv.org/abs/1306.3991)：以 Walsh-Fourier 級數實作無輔助位元對角相位電路。
- **Danz, Stollenwerk & Ciani (2025)** — [Quantum oracles for the finite element method (arXiv:2504.19827)](https://arxiv.org/abs/2504.19827)：近期針對有限元素法中反平方根牛頓疊代之空間與門數成本剖析。
- **Berry et al. (2025/2026)** — [Quantum simulation of electronic structure via quantum fast multipole method (arXiv:2510.07380)](https://arxiv.org/abs/2510.07380)：實空間第一量子化庫侖交互作用模擬脈絡。

### 3. 經典電腦算術、多分表與反平方根演算法
- **Ercegovac, Lang, Muller & Tisserand (2000)** — [Reciprocation, Square Root, Inverse Square Root, and Some Elementary Functions Using Small Multipliers (IEEE TC 49(7))](https://www.researchgate.net/publication/3044240_Reciprocation_square_root_inverse_square_root_and_some_elementary_functions_using_small_multipliers)：乘法歸一化縮減搭配小乘法器泰勒級數法（ELMT）。
- **de Dinechin & Tisserand (2005)** — [Multipartite Table Methods (IEEE TC 54(3))](https://www.computer.org/csdl/journal/tc/2005/03/t0319/13rRUILLkD9)：二分表與多分表架構之統一理論。
- **Desrentes & de Dinechin (2022)** — [Using integer linear programming for correctly rounded multipartite architectures (FPT 2022 / HAL)](https://inria.hal.science/hal-03844218)：以 ILP 進行正確捨入多分表之極致位元寬度壓縮。
- **Walczyk, Moroz & Cieśliński (2021)** — [Improving the Accuracy of the Fast Inverse Square Root by Modifying Newton–Raphson Corrections (Entropy 23(1):86)](https://www.mdpi.com/1099-4300/23/1/86) 與 [2019 前作 (Computation 7(3):41)](https://www.mdpi.com/2079-3197/7/3/41)：修正牛頓法係數以置中單側相對誤差。

### 4. 逼近理論、定點係數最佳化與有理逼近
- **Brisebarre & Chevillard (2007)** — [Efficient polynomial L∞-approximations (ARITH 2007 / HAL)](https://inria.hal.science/inria-00119513)：結合 LLL 格基規約求解有限精度定點最佳化多項式係數（`fpminimax` 演算法核心）。
- **Lim & Nagarakatte (2021)** — [RLIBM-ALL: A Novel Polynomial Approximation Method to Produce Correctly Rounded Results (arXiv:2108.06756)](https://arxiv.org/abs/2108.06756)：以離散線性規劃直接產生多格式正確捨入多項式。
- **Nakatsukasa & Freund** — [Using Zolotarev's Rational Approximation for Computing the Polar Decomposition (UC Davis)](https://www.math.ucdavis.edu/~freund/zolopaper.pdf)：Zolotarev 最佳有理函數逼近理論。
- **Gawlik (2019)** — [Rational Minimax Iterations for Computing the Matrix pth Root (arXiv:1903.06268)](https://arxiv.org/abs/1903.06268)：有理極小極大疊代收斂分析。

### 5. 其他截圖中列入之經典補充參考
- **Trefethen** — *Approximation Theory and Approximation Practice, Extended Edition*（SIAM）
- **Das Sarma & Matula (1995)** — *Faithful Bipartite ROM Reciprocal Tables*（ARITH 1995）
- **Piñeiro et al.** — *High-Speed Function Approximation Using a Minimax Quadratic Interpolator*
- **Lee et al.** — *Hierarchical Multipartite Function Evaluation*
- **Bajard, Kla & Muller** — *BKM: A New Hardware Algorithm for Complex Elementary Functions*
- **Walther (1971)** — *A Unified Algorithm for Elementary Functions*（統一 CORDIC 演算法）
- **Takagi (2001)** — *A Hardware Algorithm for Computing Reciprocal Square Root*（ARITH 2001）
- **Antelo et al.** — *Radix-4 Reciprocal Square-Root and Its Combination with Division*（IEEE TC）
- **Lomont (2003)** — *Fast Inverse Square Root*
- **Gidney & Ekerå** — *How to factor 2048 bit RSA integers in 8 hours using 20 million noisy qubits*（Quantum）
- **Gidney (2019)** — *Asymptotically Efficient Quantum Karatsuba Multiplication*（arXiv）
