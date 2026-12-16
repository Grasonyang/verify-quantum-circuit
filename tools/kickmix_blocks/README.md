# kickmix 現成積木：送什麼、收多少

這份是給「正在學這些電路怎麼搭」的人看的。
比賽主辦方的 Python 函式庫 kickmix（`import kickmix as km`）在 `km.CircuitBuilder` 上提供一批高階積木：加法、比較、查表、GF(2^m) 乘法和反元素等等。
主辦方的三份參考電路就是用這些積木寫的。
這裡回答兩個問題：

1. 每個積木要花多少 Toffoli、多佔幾個 qubit、有沒有用「量測式反算」？
2. 參考電路比公開最佳貴 14～80 倍，差距是從哪裡來的？

全部數字都是實際建電路量出來的（除非標「估算」）。

## 名詞

- **Toffoli**：三個 qubit 的 AND 閘（CCX、CCZ、受控 SWAP 都算一個），成本幾乎都在數它。
- **額外 qubit**：積木自己借來用、用完會還回 0 的暫存 qubit。invsqrt 的成本是 qubit 數 × Toffoli，dqi 是 qubit 數² × Toffoli，所以借 qubit 不是免費的。
- **量測式反算（MBU，measurement-based uncomputation）**：要把一個算好的 AND 結果清回 0 時，不再花一個 Toffoli 反算，而是在 X 方向量測它（`HMR`），量到 1 時再補一個便宜的 CZ 修正相位。所以「算出來」要 1 個 Toffoli，「清掉」是 0 個。kickmix 的 `init_and`／`del_and` 就是這一對。
- **每 shot Toffoli**：官方模擬器只在條件成立的 shot 才計入有條件的閘。這裡量到的所有積木，條件修補都只有 CZ／Z（不算 Toffoli），所以每 shot 平均 = 靜態數，沒有「平均省」。

## 怎麼重跑

```sh
cd /home/grason/code/comp/verify-quantum-circuit
.venv/bin/python tools/kickmix_blocks/bench_blocks.py        # 積木表，約 1 分鐘
.venv/bin/python tools/kickmix_blocks/build_refs.py invsqrt  # 參考電路（chem、dqi 同理）
.venv/bin/python tools/kickmix_blocks/marks.py out/kickmix_blocks/refs/dqi.kmx 4   # 依標記分段
```

`bench_blocks.py` 對每個積木建小電路，用 256 個隨機輸入模擬（零測試類的輸入一半是 0，確保兩個分支都測到），檢查結果正確、借來的 qubit 全部回到 0、相位沒有被翻。99 列全部通過。完整表在 `out/kickmix_blocks/blocks.md`。

## 1. 積木成本表（實測）

n = 位元數，m = GF(2^m) 的次數，a = 位址位元數。

| 積木 | 做什麼 | Toffoli | 額外 qubit | MBU | 規律 |
|---|---|---:|---:|---|---|
| `iadd(a, target=t)` | t += a（量子＋量子） | n=8: 7、12: 11、22: 21 | n−2 | 有 | n−1 個 Toffoli，但要借 n−2 個 qubit |
| 同上，用 `set_max_qubits` 限制只能借 e 個 | | n=9: e=0→15、2→13、3→12、7→8 | e | e>0 時有 | **2n−3−e**：每少借 1 個 qubit 多 1 個 Toffoli |
| `iadd(a, target=t, control=c)` | 受控加法 | n=8: 19、12: 27、22: 47 | n−2 | 有 | 2n+3 |
| AND 列 + `iadd` + `del_and`（參考 invsqrt 的寫法） | t += c·a | n=8: 15、16: 31、22: 43 | 2n−2 | 有 | 2n−1（AND n 個 + 進位 n−1 個） |
| `iadd(k, target=t)` | 加常數 | n=8: 6、22: 20 | n−1 | 有 | n−2 |
| `iadd(k, …, control=c)` | 受控加常數 | n=8: 9、22: 23 | n−1 | 有 | n+1 |
| `isub` | 減法 | 同 `iadd` | | | |
| `flip_if_less_than(a, b)` | 比大小（量子 vs 量子） | n=8: 8、22: 22 | n−1 | 有 | n |
| `flip_if_less_than(a, k)` | 比常數 | n=8: 7、22: 21 | n−1 | 有 | n−1 |
| `flip_if_equal(a, 0)` | 零測試 | n=8: 8、12: **12** | n | 有 | n |
| X 包住 `multi_controlled_x(a, t)` | 同樣是零測試 | n=8: 7、12: **11** | n−2 | 有 | n−1，比 `flip_if_equal` 少 1 |
| `flip_if_equal(a, 0, control=c)` | 受控零測試 | n=12: 13 | n | 有 | n+1 |
| `multi_controlled_x` k 個控制 | 多控制 NOT | k=12: 11 | k−2 | 有 | k−1 |
| `init_and` + `del_and` | 算一個 AND 再清掉 | 1 | 0 | 有 | 清掉免費 |
| `init_lookup`（w=8） | 查表 QROM | a=5: 30、7: 126、9: 510 | a | 有 | **2^a − 2**，表要補滿 2^a 列，補的列也算錢 |
| `init_lookup` + `del_lookup` | 查表再清掉 | a=5: 37、7: 144、9: 551 | a | 有 | 清掉只多 7、18、41（約 √ 量級） |
| `unary_iteration(addr, range(L))` | 逐個位址走一遍 | L=1219: 1,224；3976: 3,978 | a | 有 | 約 L，只付真的走過的列 |
| `init_gf2_mul` / `ixor_gf2_mul` | GF(2^m) 乘法 | m=4: 9、8: 27、12: **63** | 0 | 無 | 不借 qubit |
| `ixor_gf2_mul(…, control=c)` | 受控 GF 乘法 | m=8: 35、12: 75 | m | 有 | |
| `del_gf2_mul` | 清掉乘積 | 0 | 0 | 有 | 清掉免費 |
| `init_gf2_inverse` | GF 反元素（Itoh-Tsujii） | m=8: 108、12: 315 | 32、60 | 有 | `del` 要再付一次（12 位元合計 630） |
| `*_inverse_with_scaffold`（init + del） | 同上，保留中間值 | m=12: 315 | 48 | 有 | 清掉免費，但中間 qubit 一直佔著 |
| `init_gf2_div`／`div_with_scaffold` | GF 除法 | m=12: 378 | 60／72 | 有 | 反元素 315 + 乘法 63 |
| `gf2_phase_by_product` | 把乘積的某些位元打進相位 | **0** | 0 | 無 | 免費 |
| `gf2_imul(k)`／`gf2_idiv(k)` | 乘、除常數 | **0** | 0 | 無 | 只用 CX、SWAP |
| `left_rotate(t, 1, control=c)` | 受控循環移位 | n=8: 7、22: 21 | 0 | 無 | n−1 個受控 SWAP |
| `left_rotate(t, shift)` 量子位移量 | 可變位移 | n=8、3 位元: 13；n=22、5 位元: 61 | 0 | 無 | |

觀察：`multi_controlled_x` 不理會 `set_max_qubits`（上限 13 時照樣用到 23 個 qubit），`flip_if_equal` 在上限不夠時直接報錯，`iadd` 則會自動換成借較少 qubit 的寫法。

## 2. 和公開最佳電路的同一件事比較

公開電路的數字來自我們之前量過的報告（`docs/research/2026-12-15-intel/`、`docs/progress.md`）。

| 同一件事 | kickmix 積木（實測） | 公開最佳（之前實測） | 結論 |
|---|---|---|---|
| 9 位元加法列（invsqrt 主除法） | 不限 qubit：8 Toffoli、借 7 個；只借 3 個：12；只借 2 個：13 | 8 Toffoli，36 qubit 的核心只有約 3 條進位／AND 線 | **qubit 不限時一樣便宜**；在 invsqrt 的 qubit 預算下貴約 50% |
| 受控加法列 | `iadd(control=)` 2n+3；AND 列寫法 2n−1 | 除法列每位元約 1 個 Toffoli | 貴約 2 倍 |
| GF(2^12) 乘法（dqi） | 63（受控 75） | 42 | 貴 50% |
| 12 位元零測試（dqi 每個位置） | `flip_if_equal` 12；X + `multi_controlled_x` **11**，借 10 個 | 11，借 10 條梯子線 | **X + mcx 寫法一樣便宜** |
| 把 GF 乘積打進相位 | `gf2_phase_by_product` 0 | 0（相位對 Psi 線性） | **一樣（免費）** |
| 乘常數、線性轉換 | `gf2_imul` 0 | 0（只用 CX） | **一樣（免費）** |
| 查表 1,219 列 × 35 位元（化學 loader，一個 ANGLE 電路） | `init_lookup` 2,046（補到 2,048 列）；`unary_iteration` 1,224 | 約 215（全部 15 個電路每趟 3,220；82 個快取 AND + 117～123 個乘積） | 貴 5.7～9.5 倍 |
| 規格化（invsqrt，x 左移 2s） | 參考電路用受控 `left_rotate`：正向 120、反向 110 | 正向 46、反向 39.5 | 貴約 2.6 倍 |
| 反規格化（invsqrt） | 參考電路：正反各 300 | 正向 28.5（k-shift）+ 反向 39.5 | 貴約 9 倍 |

**比公開便宜的積木：沒有。一樣便宜的：** 不限 qubit 時的量子＋量子加法（n−1）、用 X + `multi_controlled_x` 寫的零測試（n−1）、`gf2_phase_by_product`（0）、乘常數（0）、`init_and`／`del_and`（1／0）。
其中加法的「一樣便宜」要付 n−2 個額外 qubit，invsqrt 付不起；dqi 的梯子線本來就有 10 條，所以零測試可以直接用。

## 3. 三份參考電路的成本拆解

分數 = 三題「參考成本 ÷ 我們的成本」的幾何平均；目前三題的比值約是 invsqrt 34.6、dqi 80.1、化學 13.7。

### invsqrt（比值 34.6）

參考電路（官方驗證 PASS，成本 2,076,774.23）：Q = 260、Toffoli 7,735（正向 3,874、反算 3,861）、37 個旋轉，Toffoli 當量 7,987.6；最差誤差只用到容許值的 0.477。
我們的 e7528f5d（成本 60,111.997）：Q = 36、每 shot 1,432.8 Toffoli、33 個旋轉，Toffoli 當量 1,669.8；誤差用到 0.9988。
比值 34.55 = qubit 7.22 倍 × Toffoli 當量 4.78 倍。

| 參考電路的段 | 正向 | 反算 | 公開最佳做同樣工作的段 | 正向 | 反算 |
|---|---:|---:|---|---:|---:|
| 規格化 normalize | 120 | 110 | 規格化 | 46 | 39.5 |
| 選區間 + 載係數 | 3 | 0 | （沒有這段） | | |
| 三次多項式 Horner | 1,071 | 1,071 | 開根號 sqrt | 65 | 65 |
| 平方 y0² | 442 | 442 | DIV1 + DIV2 + u² | 304 | 327（DIV 反算）|
| 乘 M | 1,043 | 1,043 | 主除法 | 202 | 292（核心反算）|
| 3 − z | 28 | 28 | | | |
| 乘 y0 | 867 | 867 | | | |
| 反規格化 denormalize | 300 | 300 | k-shift | 28.5 | |
| 相位 | 每個輸出位元一個 Z_POW（37 個非 Clifford） | | 相位多工 | 64 + 33 個旋轉 | |

右半邊只是照「在流程中的位置」對齊，兩邊做的計算並不相同（演算法不同）。

依積木分（`marks.py` 最內層標記）：加法的進位 4,228（55%）、做部分乘積的 AND 2,618（34%）、受控移位 820（11%）、其他 69。

倍數從哪來：

- **qubit 7.2 倍（260 vs 36）**：參考電路每個中間值都開自己的暫存器（y1 40、四個係數 68、平方 28、z 30、scratch 30、旗標 10），加法再借 n−2 個 qubit。公開電路把 x 原地拿來算開根號，暫存只有 14 條。
- **Toffoli 5.4 倍（7,735 vs 1,433）**：演算法不同。參考用三次多項式 + 一步牛頓法，要做四個 17～30 位元寬的乘法；每一列乘法要先做 AND 再加（2n−1），光 AND 就佔 34%。公開用開根號 + 窄除數的除法 + 泰勒展開，運算寬度窄很多，列的成本約每位元 1 個。
- 兩者的反算都約等於正向（MBU 只省掉 AND，不省加法）。

### dqi（比值 80.1）

參考電路：Q = 1,893、靜態 Toffoli 5,725,461（有條件的 1,437,345 是 Forney 段，條件是該位置的量測值不為 0，機率 4095/4096，所以每 shot 幾乎等於靜態）。
公開 d856：Q = 900、每 shot 316,114 Toffoli。
比值拆開 = Toffoli 18.1 倍 × qubit² 4.42 倍（1,893² / 900²）≈ 80。

頂層四段：正向 EEA 2,109,450、Chien + Forney 1,444,737、反向 EEA 2,109,450、初始位移（正反）61,824。

| 參考電路的段（正向 + 反向） | Toffoli | 佔比 | 主要積木 |
|---|---:|---:|---|
| EEA 的乘加掃描 sweep_positions | 2,873,908 | 50% | 每一輪對所有位置做受控 `ixor_gf2_mul`（75） |
| Chien + Forney（每個位置一次，4,095 個） | 1,437,345 | 25% | 每個位置：GF 反元素 315 + 兩次零測試和一個 AND 36 = 351 |
| EEA 的 shift_b_array_right（含 unary_iteration） | 474,752 | 8% | 受控搬移 |
| EEA 的 swap_a_and_b | 396,492 | 7% | 受控 SWAP |
| EEA 的商 quotient_div | 346,320 | 6% | `init_gf2_div_with_scaffold`（378） |
| 其餘（旗標、計數器、初始位移） | 196,644 | 3% | 比較、加常數 |

依積木分：GF 乘法（含反元素裡的乘法）3,667,293，佔 64%。

倍數從哪來：

- **掃描段 351 vs 11 個 Toffoli／位置（32 倍）**：參考電路在每個位置都算一次 GF 反元素（Forney 公式）；公開電路把「這個位置是不是錯誤」化成一個 12 位元線性像的零測試（11 個），錯誤值的相位用線性關係免費打進去。光這段，參考 1.44M、公開約 4.5 萬（估算：11 × 4,095）。
- **解 key equation 的方式**：參考用同步化的 EEA，固定跑 222 輪，每輪掃過所有係數位置做受控乘法；公開用依權重調整步數的類 Berlekamp-Massey 鏈（chain 55.6k + expand 30.9k），乘法次數少約一個數量級，每個乘法也只要 42（參考 63～75）。
- **qubit 1,893 vs 900**：參考把 a、b 兩組多項式、商、反元素的中間值（每次 48 個）都另開 qubit；公開把 840 條徵狀線本身拿來當暫存。因為成本是 qubit²，這裡是 4.42 倍。

### 化學 dfthcsos（比值 13.7）

成本 = lambda_eff × Toffoli × qubit。官方驗證的數字（`out/verify/dfthcsos.json` 是參考，`out/verify/public-ozertuu/dfthcsos.json` 是公開最佳）：

| 項目 | 參考（形狀 65,60,60，brot 12） | 公開最佳（9,127,45，brot 7） | 倍數 |
|---|---:|---:|---:|
| lambda_eff | 49.30 | 46.86 | 1.05 |
| ANGLES 查表電路，每趟 | 39,740（10 個電路 × 3,974） | 3,220（15 個電路） | 12.3 |
| state prep + Givens（公式算，不是我們寫的電路） | 13,757 | 6,422 | 2.1 |
| Toffoli 合計（查表算兩趟） | 93,237 | 12,862 | 7.25 |
| qubit | 730 | 405 | 1.80 |

參考的查表電路就是普通的 unary iteration：3,976 列每個電路約 3,974 個 Toffoli，和 kickmix `unary_iteration` 的「約 L」規律一樣。
就算用公開的數字表（1,219 列），kickmix 的查表也要每個電路 1,224，是公開 loader（約 215）的 5.7 倍。
公開便宜的原因是 loader 用了表格本身的結構（快取 AND 和共用乘積），而且數字表只有 7 位元、拆解形狀更省；這兩樣都不在 kickmix 積木裡。

## 4. 一句話結論

kickmix 的積木在「單一動作」上大多是教科書最佳（加法 n−1、零測試 n−1、清掉 AND 免費、常數乘法和相位打入免費），但前提是 qubit 給得夠；在 invsqrt 那種 qubit 很緊的預算下，加法會貴約 50%。
三題參考電路之所以貴 14～80 倍，主要不是積木本身貴，而是演算法和資料排法：invsqrt 用寬乘法和各自獨立的暫存器，dqi 每個位置算反元素、EEA 固定跑滿，化學的查表沒用到數字表的結構。
GF(2^12) 乘法（63 vs 42）和查表（約 L vs 約 √(L·位元)）是積木本身比公開做法貴的兩個地方。
