# 規格：置中分段二次多項式 1/√x（給蓋電路的人）

這份規格描述 Gemini 文章 4.1 節方案的**位元精確**版本。
電路每一步的整數結果都要和參考實作 `poly_model.trace()` 一模一樣，這樣全部 3,133,452 個 x 的誤差就和這裡量到的數字一樣。

- 參考實作：`tools/invsqrt_poly/model/poly_model.py` 的 `trace(cfg, coef, x)`（單一 x，全部是 Python 整數，回傳每個中間值）。
- 向量版：同檔 `evaluate()`，對全部 x 算誤差（和官方驗證程式同一套 2^-64 圈的整數比較）。
- 兩者已互相核對：每份規格隨機抽 3,000 個 x 再加邊界值（1、2、3、4、2 的冪次、最大值、最壞 x），Y 和誤差全部相同。

## 有哪幾份規格

| 資料夾 | 用途 | 乘法語意 | max \|err\|/tol | min_margin（圈） | rotation |
|---|---|---|---:|---:|---:|
| `spec/B_article_widths_rows/` | **建議先蓋這份**：文章的位寬 (27,17,9)、u=(13,9)、cut=38，乘法用「截斷列」，電路照列加就好 | rows，g1=1、g2=2 | 0.9392 | 3.628e-12 | 35 |
| `spec/A_article_widths_exact/` | 同樣位寬，但乘積是「完整乘積再 floor」（文章數字最可能的來源），電路要算完整乘積 | exact，g1=1、g2=0 | 0.5705 | 1.695e-11 | 35 |
| `spec/C_min_score_S512/` | 掃描中估計 Q×C 最小（分開累加器的記帳）：S=512、w=(27,16,6)、u=(12,5)、cut=37 | rows，g1=1、g2=2 | 0.9325 | 2.308e-12 | 34 |
| `spec/D_min_qubits_S512/` | 掃描中估計 qubit 最少（原位累加的記帳）：S=512、w=(27,15,5)、u=(12,5)、cut=39 | rows，g1=2、g2=2 | 0.9865 | 8.041e-13 | 36 |

C、D 的 cut 和 LY + q 不一定相等：C 的 LY = 28、cut = 37，q = 10 時最低一位會被 floor 掉（步驟 9 的一般公式）。
其他組態（掃描找到的）可以在 `poly_model.py` 的 `SPEC_CONFIGS` 加一行，再用 `poly_model.py spec --names <名稱>` 產生同樣格式的檔案；見 NOTES.md。

每份資料夾內：

- `coeffs.json`：`config`（所有參數，含推導出的 L0、L1、L2、LY、S、T、n_rot）＋ `table`（每列 idx、r、j、c0、c0_stored、c1、c2）。
- `coeffs.npz`：同樣的 c0、c1、c2（int64 陣列，長度 S，索引 = idx）。
- `result.json`：全部 x 的誤差統計、中間值的範圍、估計成本。
- `vectors.json`：400 個 x 的逐步中間值（可直接當電路模擬的對照答案）。

## 符號

- x：22 位元輸入，1 ≤ x ≤ 3,133,452，little-endian 放在 `x` 暫存器。
- 所有「值」都是非負整數，旁邊註明它代表的實數單位，例如「Y（單位 2^-28）」表示實數 Y·2^-28。
- 以下用規格 B 的數字舉例（k=7、w0=27、w1=17、w2=9、u1=13、u2=9、half1=1、g1=1、g2=2、cut=38）；括號內是一般公式。

## 步驟

### 1. 正規化（單導一）

```
e = floor(log2 x)            0..21（5 位元：q = e >> 1 佔 4 位、r = e & 1 佔 1 位）
M = x << (21 − e)            M ∈ [2^21, 2^22)，bit 21 恆為 1
```

電路要原位把 x 左移成 M，並留下 (q, r)。反算時再移回去。

### 2. 查表索引與區間內偏移

```
T    = 21 − k = 14                       區間內偏移的位數
j    = (M >> 14) & 127                   M 的 bits 20..14（k = 7 個高小數位）
idx  = r·128 + j                         0..255（S = 2^(k+1)）
tail = M & (2^14 − 1)                    M 的 bits 13..0
```

idx 的位元順序可以自己排（例如 j·2 + r），只要查表的內容跟著換。

### 3. 置中＋一補數有號大小（0 Toffoli）

```
s = 1 if tail < 2^13 else 0             s = NOT(tail bit 13)：對 bit 13 打一個 X 就變成 s
a = tail − 2^13        （s = 0）
a = 2^13 − 1 − tail    （s = 1）         = tail 的低 13 位逐位 XOR s：用 13 個 CNOT（控制 s）
```

a 是 13 位元，a ∈ [0, 8191]。s = 1 表示「在區間中點左邊」。

**和文章的差別（必要的修正）**：一補數得到的是 |v| − 1/2（v 是到真正中點 8191.5 的距離），文章說這個 −1 LSB 偏移「在步驟四吸收」，實測吸收不掉（見 NOTES.md）。修正法：外層乘法的乘數用 `A1 = 2a + 1`，也就是在 a 後面接一個**恆為 1 的常數位元**（權重 2^-14），等於 |s_u| = (a + 1/2)·2^-13，左右對稱。這個常數位元不需要 qubit，只是乘法多一列「永遠加」的部分積。

### 4. 查表（QROM，依 idx）

| 係數 | 單位 | 位寬 | 規格 B 的範圍 | 備註 |
|---|---|---:|---|---|
| c0 | 2^-27（L0 = w0） | 27 | [2^26, 2^27) | 最高位（2^-1）恆為 1，只要存低 26 位：`c0_stored = c0 − 2^26` |
| c1 | 2^-26（L1 = k+2+w1） | 17 | ≤ 130,310 | \|C1\| |
| c2 | 2^-26（L2 = 2k+3+w2） | 9 | ≤ 382 | C2 |

查表內容在 `coeffs.json` 的 `table`。

### 5. 內層乘法 T2 = C2·|s_u| 的前段

```
A2 = a >> (13 − u2) = a >> 4          a 的前 9 位（a 的 bits 12..4），f2 = 9 個小數位
T2（單位 2^-(L1+g2) = 2^-28） = Σ_{i=0..8} A2 的 bit i · (c2 · 2^i >> 7)
                                     （一般：右移量 sh2 = L2 + f2 − (L1 + g2)；i > sh2 時改成左移）
```

`mul = "rows"`：**每一列先截斷再相加**。第 i 列 = `c2 >> (7 − i)`（i = 8 時是 `c2 << 1`）。
每列實際的位元數：2, 3, 4, 5, 6, 7, 8, 9, 9。T2 ≤ 1,520（11 位元）。

`mul = "exact"`（規格 A）：`T2 = (c2 · A2) >> sh2`，完整乘積再 floor（g2 = 0 時 sh2 = 9）。

### 6. S1 = |C1| − C2·s_u

```
S1（單位 2^-28） = c1·2^g2 − T2   （s = 0）
                 = c1·2^g2 + T2   （s = 1）
```

規格 B：S1 ∈ [131,267, 522,760]（19 位元，恆正）。用 s 控制加或減：減法可以寫成 X^s …加… X^s 的一補數技巧。

### 7. 外層乘法 P = S1·|s_u|

```
A1 = 2a + 1                         14 個小數位（f1 = 14），最低位是常數 1
P（單位 2^-LY = 2^-28） = Σ_{i=0..13} A1 的 bit i · (S1 · 2^i >> 14)
                                     （一般：sh1 = (L1 + g2) + f1 − LY）
```

`rows`：第 i 列 = `S1 >> (14 − i)`。第 0 列（常數位元）每個 x 都要加。
每列位元數 5, 6, …, 18。P ≤ 522,724（19 位元）。

### 8. Y = C0 − s_u·S1

```
Y（單位 2^-28） = c0·2^g1 − P   （s = 0）
                = c0·2^g1 + P   （s = 1）
```

不變量（全部 x 實測）：2^27 ≤ Y < 2^28，也就是 Y ∈ [1/2, 1)。
所以 Y 的最高位（2^-1）恆為 1，不用 qubit；也不會進位成 1.0（搜尋係數時已經加了這個限制）。

### 9. 依 q 右移、打相位

```
Z = Y << (cut − LY − q) = Y << (10 − q)      規格 B：cut − LY = 10 ≥ q，所以沒有截斷
相位 = Z · 2^-38 圈 = Y · 2^-(28+q) 圈
```

一般情形 cut − LY − q < 0 時改成 `Z = Y >> (LY + q − cut)`（floor，低位直接不打相位）。

相位閘：Z 的第 b 位（權重 2^-(38−b)）：
- 權重 2^-1、2^-2：Clifford（Z、S）。
- 權重 2^-3：一個 T。
- 權重 2^-4 … 2^-38：每位一個 Z_POW rotation，共 n_rot = cut − 3 = 35 個。

打完相位後，把 9 → 1 全部反算回去（右移、乘法、查表用 HMR 量測反算、正規化）。

## 驗證用的數字（規格 B，全部 x 實測）

| 量 | 值 |
|---|---|
| max \|error\|/tol | 0.9392（最壞 x = 997,248） |
| 最大相對誤差 | 5.598e-08（容許 2^-24 = 5.960e-08） |
| min_margin | 66,916,117 × 2^-64 = 3.628e-12 圈 |
| rotation eps | π·min_margin/n_rot = 3.256e-13 |
| 每個 rotation 的 T 數 | 0.56·log2(1/eps) + 5.3 = 28.53 |
| rotation 成本 | 35 × 28.53 / 4 = 249.6 Toffoli-eq（另加 1 個 T = 0.25） |

規格 A 對應的數字在 `spec/A_article_widths_exact/result.json`（0.5705、1.695e-11 圈、238.7 Toffoli-eq）。

## 怎麼對照

```python
import json, numpy as np, sys
sys.path.insert(0, "tools/invsqrt_poly/model")
import poly_model as pm
d = json.load(open("tools/invsqrt_poly/model/spec/B_article_widths_rows/coeffs.json"))
cfg = pm.Config(**{k: d["config"][k] for k in pm.Config.__dataclass_fields__})
coef = dict(np.load("tools/invsqrt_poly/model/spec/B_article_widths_rows/coeffs.npz"))
t = pm.trace(cfg, coef, 997248)   # dict：e q r M j idx tail s a c0 c1 c2 A2 A1 T2 S1 P Y shift Z theta target tol error ok
```

電路模擬時，在每一步之後讀出暫存器，和 `t` 的同名欄位比較即可。
