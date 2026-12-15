# tools/dqi_gen/conv：dqi conversion 段的成本拆解（2026-12-15）

目標：讓我們自己的 889 qubit 產生器（`tools/dqi_gen/`）的 conversion 段變便宜，追上 d856。
結論：這一輪**沒有做出可量測的節省**。下面是量到的拆解，以及每個槓桿為什麼在 889 qubit 下動不了。

## 檔案

| 檔案 | 做什麼 |
|---|---|
| `conv_roles.py` | 讀 `../conv_redesign/conv_table.py` 的 `*.raw.json`，把 conversion 的 Toffoli 依角色分類（源多項式鏈、payload、除法、border、葉、final cells），正向／返回分開。xform 的乘法按每層公式拆成源鏈與 payload，並檢查加總和量到的一致。 |

## 重現

```sh
# 1. 帶標記的快速重建（約 2 分鐘；前一位已建好：out/dqi_gen/conv_redesign/base_tag）
.venv/bin/python tools/dqi_gen/build_mliston.py --out out/dqi_gen/conv_redesign/base_tag --fast \
    --hook tools/dqi_gen/hooks/stage_tags.py --hook tools/dqi_gen/conv_redesign/conv_tags.py
# 2. 標記路徑 → 靜態 Toffoli（約 1 分鐘，1 GiB）
.venv/bin/python tools/dqi_gen/conv_redesign/conv_table.py out/dqi_gen/conv_redesign/base_tag/build/dqi.kmb \
    --out out/dqi_gen/conv/base_table.json
# 3. 依角色分類
.venv/bin/python tools/dqi_gen/conv/conv_roles.py out/dqi_gen/conv/base_table.raw.json
```

## 量到的拆解（靜態 Toffoli；conversion 段沒有條件跳過，靜態＝執行）

| 角色 | 正向 | 返回 | 合計 |
|---|---:|---:|---:|
| 每層 GF(2^24) 除法與還原 | 9,792 | 13,464 | 23,256 |
| 源鏈 c、e 計算＋還原（xform，每方向 272 個乘法） | 11,424 | 11,424 | 22,848 |
| payload 殘值打包（cross／pencil，O(層數²)） | 9,768 | 7,392 | 17,160 |
| payload 尾巴（xform，每方向 128 個乘法） | 5,376 | 5,376 | 10,752 |
| final cells（含 top_trace） | 2,688 | 6,672 | 9,360 |
| border：U+=A·H、B=Be+q·A 及還原 | 2,226 | 2,226 | 4,452 |
| 葉（centre） | 2,166 | 2,193 | 4,359 |
| 頂層純量除法 | 192 | 285 | 477 |
| 合計 | 43,632 | 49,032 | 92,664 |

單位成本（從標記量到）：GF(2^12) 乘法 42、GF(2^24) 乘法 99、GF(2^24) 反元素的 norm 部分 108、
就地除法一個字 = 99（乘共軛）＋84（乘 1/norm）＋共用的 108。

實際在跑的 conversion 不是 `emit_fusion.py` 原樣：`held_phase_splice.change(..., 'timed-mask')` 把 fwalk 換成 direct 版
（每層 r = a_m/b_m 一次除法、(q, h0, h1) = (b_m, y0_m, y1_m)/c_m 共用一次反元素），final cells 是
`terminal_jet_native.install_scope` 版。`split_finish.py`（拆成兩個實數點的 place）沒有被用到。

## 每個槓桿的結論

- **(a) 子體乘法**：我們的 conversion 沒有任何乘數落在子體或有已知零位元；乘法全是量子×量子的一般 GF(2^12)／GF(2^24) 乘法
  （`atoms.py` 把它們切成 GF(8)/GF(16) 原子：m3 31,896 T、m4 10,332 T，就是 42 與 99 的分解方式，不是被縮減的乘法）。
  d856 那些 15/20/36/40 T 的小原子在每層重複出現同一組（約 126 T），我推測是它的 GF(4096) 反元素，不是一般乘法的縮減版（推測，未逐位驗證）。
- **(b) xform**：乘的是 r(x_i)·b(x_i)，兩邊都是量子值，沒有常數乘法；每層 c 取 n-1 點、e 取 n-2 點已經是最少點數。
  用下一個 place 的殘值代替兩個點要一個 GF(2^24) 乘法（99）> 兩個點（84），更貴。
- **(c) 反元素與除法**：
  - 在 conversion 裡只有 24 個空 qubit（進入時 865 live，上限 889）。共用反元素要讓 12 qubit 的 1/norm 活著跨過另一個
    `_adjoint_consume`（要 24 個暫存），合計 36 > 24，所以 final cells 返回那兩次除法沒辦法共用（每 place 多付一次 108）。
  - Montgomery 批次反元素要存中間乘積（每個 12 qubit），同樣沒空間；而且 108 < 3 個乘法（126），本來就不划算。
  - 改成投影式（不除、帶純量）會在每個求值點多一個量子乘法（n-1 個 × 42），遠大於省下的 108＋84。
  - 拆成兩個 GF(4096) 點的 place（`split_finish.py`）讓除法變成純量除法，但每次除以零的機率變成 1/4096，失敗率會爆。
- **(d) 正向／返回不對稱**：返回多 5.4k，其中 4.0k 在 final cells：正向是就地乘 s（便宜，舊值用量測丟掉、相位延後償還），
  返回必須除以 s（要反元素）。數學上 M=[[s,0],[a,s]] 的反矩陣一定含 1/s；把 v 先乘 s、再一起除以 s 與 s²（共用 norm）
  按單位成本估算每 place 只省約 9 T（估算，沒有建出來），不值得做。源鏈本身正反兩向對稱（各 272 個乘法）。
- **border**：B = Be + q·A 每方向算一次再還原（34 個乘法，兩方向共 2,856 T）。掃描需要原本的 Be（每個位置測 D(x)=Be(x²)+x·A(x²)
  是否為零，必須是 D 的線性函數）；留著 B 的話 D(x)=B(x²)+(x+q)A(x²) 不再是線性的，所以不能省。

## 和 d856 的差距在哪（量到的部分）

d856 的 prescan 拆成「往下」約 13.2k、「往上」約 16.5k、尾段約 3.1k（`out/dqi_gen/conv_lift/prescan_passes.txt`）。
我們正向往下約 18.7k、往上約 22k（由上表各角色按往下／往上歸類加總，粗估）。d856 每層往下的乘法趟數是 c 取 k 點、接著三趟各 k-3 點（e 與兩個 payload），
我們是 c 取 n-1 點、三趟各 n-2 點；也就是 d856 每趟少算兩個點，三趟共少 6 個乘法／層，而且最上層 c 只取 14 點（我們 16 點）。
往下的分段（以指令行號 1,150,000 切）和「三趟對應 e 與兩個 payload」是我讀趟表的判讀，不是逐位驗證。
如果判讀正確，差別在表示法層級（d856 的 e 與 payload 尾巴用了不同的 chart），要追上 d856 得重做 fwalk 的表示法，不是局部修改。
