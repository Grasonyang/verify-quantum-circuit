# invsqrt：maoxin123 的 37q／36q 是不是從 ThemBones 產生器輸出改出來的？（issue #55）

## 白話結論

- **不是。** maoxin123 的 37q（fb9f8e5a）不是把 ThemBones 產生器的原始輸出「合併幾條線、把幾個值改成量測後重算」改出來的。
  它是同一個設計（family C）用**另一支產生器重新做出來**的電路，每一段的算術都不一樣。
- 所以 issue #55 的假設不成立，「把手工改法寫回 ThemBones 產生器」這條路**沒有可以抄的改法**。依停止條件停在步驟 2，沒有做出新的候選電路。
- 原本的證據「兩者每 shot 都是 1,401.875 Toffoli」是**巧合**：
  - 總數一樣，但六個階段沒有一段相同（下表）；
  - maoxin 的前一版 6709af70 是 1,402.374，靠一個 −0.5 的相位摺疊才變成 1,401.875（manwithacat manifest 的記錄）。
- 目前最佳仍是 19ac00a3（36 qubit，60,127.77）。

## 做了什麼

1. **產生器原始輸出**：沿用上一輪重建的 `tb-gen/w1/m9r/e_real/invsqrt.kmb`（emit log：`toffolis_exp 1401.88 static 1493 wires 40`）。這次沒有重跑 310 秒的重建，只用模擬再確認一次：x 還原、scratch 歸零，取樣 Toffoli 1,402.1。
2. **新工具 `tools/invsqrt_product_match.py`**：比「算了什麼」而不是比指令文字。
   - 每個 Toffoli 算的是兩個控制 qubit 的 AND（乘積），它是 x 的函數。
   - 兩份電路跑同一批 x，把每個乘積在各 x 上的值做成指紋。
   - 如果 B 只是 A 重新編號、把值量測丟掉再重算，B 的乘積幾乎都能在 A 找到。
3. 用 `invsqrt_profile.py`、`invsqrt_span_trace.py`、`invsqrt_qubit_roles.py` 把三份電路切成同樣意義的六個階段，比每段的 Toffoli 與寬度。

## 結果

### 表 1：Toffoli 乘積指紋（8,192 個 x）

| A → B | A 的乘積種類 | B 的乘積種類 | 共有 | B 的 Toffoli 裡共有的比例 |
|---|---:|---:|---:|---:|
| 產生器原始輸出 → maoxin 37q（fb9f8e5a） | 801 | 1,331 | 69 | **11%** |
| maoxin 37q → maoxin 36q（c52e0b94）（2,048 個 x） | 1,317 | 1,131 | 345 | 43% |

- 原始輸出 → 37q：共有的 11% 全部落在頭尾的正規化與開根號前幾位（兩邊都照 family C 的同一份計畫做）。
  中間 1,240 個 Toffoli（修正除法、高階段、主除法、轉相位、反算）**一個都對不上**。
- 37q → 36q：開頭的 240 個 Toffoli（正規化、開根號、第一段除法）和結尾對應的反算幾乎完全相同（共有 88%～100%），中間約 800 個 Toffoli 整段換掉（共有 0%～30%）。
  這也不是幾處手工修改，是換參數重新產生（manifest 寫「m = 7, R = 0」）。

### 表 2：同樣意義的六個階段，每 shot Toffoli

切點定義：m = x·4^k（正規化後的值）全部 bit 出現 → m 全部被開根號吃掉 → 第一個 rotation → 最後一個 rotation → 反算到 m 的第一個 bit 重新出現 → 結束。

| 階段 | 產生器原始輸出（40 線） | maoxin 37q | maoxin 36q | 37q − 原始 | 36q − 37q |
|---|---:|---:|---:|---:|---:|
| 1 正規化 | 52.0 | 46.0 | 46.0 | −6.0 | 0 |
| 2 開根號（到 m 用完） | 111.0 | 88.0 | 88.0 | −23.0 | 0 |
| 3 正向除法與高階段 | 475.0 | 482.5 | 498.7 | +7.5 | +16.2 |
| 4 轉相位（33 個 rotation） | 72.0 | 90.8 | 89.7 | +18.8 | −1.1 |
| 5 反算除法 | 534.8 | 560.9 | 590.8 | +26.1 | +29.9 |
| 6 反開根號、反正規化 | 157.4 | 133.5 | 133.4 | −23.9 | −0.1 |
| 合計（取樣） | 1,402.2 | 1,401.7 | 1,446.7 | −0.5 | +45.0 |
| 峰值寬度（affine rank） | 39 | 37 | 36 | | |
| 指令數 | 25,912 | 36,521 | 35,560 | | |

- 原始輸出與 37q：**六段都不同**，差距 −24 到 +26，只是加起來剛好抵銷。
  （各段切點在兩個設計裡的意義不完全一樣：ThemBones 的開根號只做 8 位，maoxin 做滿 10 位並留下帶號餘數。所以不能直接說「maoxin 的頭尾便宜 53」。）
- 37q → 36q：少 1 個 qubit 的代價是 +45 Toffoli（+3.2%），全部在除法（階段 3、5）。

### 其他結構差異（原始輸出 vs 37q）

| 項目 | 產生器原始輸出 | maoxin 37q |
|---|---:|---:|
| CSWAP | 149 | 54（另有 87 個 SWAP） |
| 條件區塊（PUSH_CONDITION） | 326 | 1,849 |
| 帶條件的 CCX | 165 | 751 |
| HMR（量測） | 1,257 | 1,968 |
| 反算主除法 | 沒有重複的迴圈結構 | 約 7 圈幾乎相同的迴圈（每圈約 2,176 條指令、靜態 96 個 CCX、平均只執行 24 個） |

maoxin 的做法是大量使用「量測後依結果才執行」的區塊：靜態 CCX 多（1,935 對 1,503），但平均執行的一樣多。這是另一套反算策略，不是在 ThemBones 輸出上能逐處對照的修改。

### manifest 的來源記錄（manwithacat 整理）

- fb9f8e5a：「maoxin123's 37-qubit family-C plan …, one step on from 6709af70: 1,401.875 mean Toffolis per shot (was 1,402.374)」；
  貢獻者列的是 Syed Asad Ali（原始產生器線）、ThemBones（family-C **設計**）、Rithvik Redrouthu（**37-qubit layout d2148a7c**）。
- maoxin123 之前的作品（62q、46q、44q）都是自己重排 Syed 的產生器。37q 是他照 family C 的計畫、參考 Rithvik 的 37q 排法做的，不是拿 ThemBones 的輸出檔來改。

## 為什麼停在步驟 2

任務的停止條件：「改法無法機械化（例如每處都是個案手工調整、超過約 50 處）就停」。實際情況比這更徹底：

- 沒有「改法」可抽。原始輸出和 37q 之間 89% 的 Toffoli 算的是不同的東西，六個階段的成本全部不同。
- 要重現 37q／36q，等於重寫一支 maoxin 的產生器（正規化、10 位開根號、條件式反算迴圈），這不是 patch。
- 步驟 3～4（寫 patch、疊 Entangled 的省法、疊 phase repair）都以步驟 2 為前提，所以沒有做；也沒有新的候選電路可以送驗證。

## 還剩什麼路（都比這張票大）

1. **讓 ThemBones 產生器自己降寬**：上一輪已知 cap < 39 會在 H1 sword table、row-24 undo、END lanes 三處中止。
   這是改 1.9 萬行產生器的排程，沒有現成的範本可以抄；本票的結果讓它少了一條捷徑。
2. **自己寫一支 family C 產生器**（照表 2 的階段）：好處是之後能自由疊 Entangled 的 s3 省法。工作量是週等級。
3. **35 qubit 的線索**：maoxin 從 37 到 36 花了 +45 Toffoli，換到 −2.7% 的 Q，淨收益只有 −0.12%（還要加上他另外找到的 rotation 餘裕才有）。
   36 → 35 的損益平衡是 +47.7 Toffoli-eq。同一個設計再降一格，預期最多打平。這和 #16、研究報告 §3.1 的結論一致：**35q 要換設計，不是再擠一次。**

## 重現

```bash
R=/tmp/claude-1000/s/074705001606/scratchpad/invsqrt-runs      # 上一輪的重建（暫存區，可能被清）
D=~/.datasets/vqcc-public/manwithacat-apache-invsqrt-extra/circuits/invsqrt
.venv/bin/python tools/invsqrt_product_match.py $R/tb-gen/w1/m9r/e_real/invsqrt.kmb $D/fb9f8e5aa5ce.kmb --shots 8192
.venv/bin/python tools/invsqrt_product_match.py $D/fb9f8e5aa5ce.kmb $D/c52e0b946cdd.kmb
.venv/bin/python tools/invsqrt_span_trace.py $D/fb9f8e5aa5ce.kmb trace 0:36521     # 表 2 的切點
.venv/bin/python tools/invsqrt_profile.py $D/fb9f8e5aa5ce.kmb --csv m37.csv        # 表 2 的 Toffoli
```

表 2 的切點（指令編號）：原始輸出 550／2466／9377／9865／23083；37q 742／2082／7601／9123／34287；36q 754／2443／10592／11767／32715。

數字都是取樣估計（profile 1,024 個 x、指紋 2,048～8,192 個 x），不是全部 x 的精確值；結論靠的是 11% 對 89% 這種量級的差距，不受取樣誤差影響。
