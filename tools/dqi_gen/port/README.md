# tools/dqi_gen/port：把 d856 的 conversion 搬進我們的 889 qubit 產生器（2026-12-15）

## 結論（先看這段）

- **沒有做出任何節省，也沒有新的電路。** 這次沒有改產生器；唯一的建置是加了標記、Toffoli 和 qubit 都沒變的探測版。
- 「d856 每層 e 和兩個 payload 各少算 2 個點」這個讀法，**看趟數是對的，但省多少是錯的**。
  用重播傾印量到（第 2、3 層，2,048 發）：d856 每趟確實少 2 個乘法。少掉的資訊它在每層結尾另外用一塊 **196 T** 補回來，
  這塊是 1 個 GF(4096) 乘法 42 T，加上 14 個 4×4 小乘法共 154 T。
  所以每層實際只省 3×2×42 − 196 = **56 T**，不是 252 T。
  上一輪估的「往下 5.5k」是把這 196 T 當成不用錢算出來的。
- 照量到的結構推算（估計，沒有建出來）：所有往下的趟都換成 d856 的做法，正向加返回最多約 56 × 7 層 × 2 ≈ **0.8k T**，
  不到打平 d856 所需 9,101 T 的一成。
- 在我們的表示法裡，少算的 2 個點最便宜只能用 1 個 GF(2^24) 乘法補（99 T），比 2 個點（84 T）**每趟多 15 T**，
  所以直接照「少 2 點」去改一定變貴；這是單位成本算的，沒有建出來量。
- d856 其餘比較便宜的地方，量到它們都要更多空 qubit：
  - conversion 期間 d856 只 live 852 個 qubit（= D 36 字 + N 35 字），上限 900，**有 48 個空 qubit**。
    我們 live 865、上限 889，只有 24 個空。
  - d856 做除法時 live 會升到 876 或 877，也就是多出 24 個 qubit 存一個 24 位元的值。
    它的單一除法 267 T、三個目標共用一個除數 465 T；我們是 294 T 和 657 T。
  - 我們多 live 的 13 個 qubit 是 key equation 的 carry[12:]（12 個）和 gauge flag（1 個）。
    量到 carry[12:] 不是 D、N 的線性函數，所以不能用 CX 免費暫時清掉。
    gauge flag 在這 2,048 發裡全是 0，但它在少數輸入時會帶資訊，也不能拿來用。
  - 用加 qubit 換省 Toffoli 不划算：每多 1 個 qubit 約等於 750 T。
    給 conversion 24 個空 qubit要 +24 個 qubit（約 18k T），除法全部照 d856 的價格也省不到這麼多（估計約 7k）。
    要讓 final cells 返回共用反元素需要 36 個空 qubit（+12 個 qubit，約 9k T），只省約 0.9k。
- 所以這條線的判斷是：d856 的 conversion 便宜，不是靠局部的點數技巧，而是靠更多空 qubit（48 對 24）和不同的頂層結構。
  頂層結構是指 d856 往下時從來沒有 c 取 16 點那一趟，最上一層只在往上時出現，也就是 x15、x16 和三個 x17。
  在 889 qubit、carry 必須跨過 conversion 的前提下，這些都搬不過來。

## 檔案

| 檔案 | 做什麼 |
|---|---|
| `formtrack.py` | 從某個傾印點沿 `.kmx` 追蹤每個 qubit 的仿射形式（傾印當下各 qubit 值的 XOR 加常數），記下每個 CCX 的兩個控制形式；另有讀傾印、GF(2) 增量基底的小工具。 |
| `probe_l2.py` | 第一輪秩檢定（7 個傾印點）。檢查行號對齊，看 d856 第 2 層三趟的運算元維度，以及第 3 層 c 趟、e 趟和三個被除數的資訊在哪一點才齊。 |
| `probe_levels.py` | 第二輪（16 個傾印點）。列出第 2、3 層每一段新增幾維非線性資訊，並拆開每層結尾那塊 196 T 的運算元來源。 |
| `tagpos.py` | 列出 `.kmb` 裡 `@dg:` 標記的指令位置，給 `dqi_replay.py --dump-at` 用。 |
| `hooks/record_seam.py` | 產生器掛鉤。記下 conversion 進入時 D、N 的 qubit 編號，以及 key 記錄的 carry 和 gauge flag，寫成 `seam_wires.json`；並在進入處寫一個標記。不改任何閘。 |

輸出都在 `out/dqi_gen/port/`：
`d856dump/`、`d856dump2/` 是 d856 的重播與傾印，`probe_l2.txt`、`probe_levels.txt` 是秩檢定結果，
`seam/` 是探測版建置，`seam_dump/` 是它在 conversion 進入點的傾印。

## 量到的東西

### d856 第 2、3 層每一段新增的資訊（`probe_levels.txt`）

第 2 層是 n = 13（c 有 12 個係數），第 3 層是 n = 11。「字」= 12 位元。

| 段落 | d856 的乘法數 | 新增資訊（字） | 我們同一段的乘法數 |
|---|---:|---:|---:|
| L2 c 趟 | 12 | 12 | 12（n−1） |
| L2 e 趟 | 9 | 9 | 11（n−2） |
| L2 payload0 趟 | 9 | **8** | 11 |
| L2 payload1 趟 | 9 | **8** | 11 |
| L2 結尾塊（m12 42 T ＋ 14 個 4×4 共 154 T） | 196 T | 5.75 | — |
| L3 c 趟 | 10 | 10 | 10 |
| L3 e 趟 | 7 | 7 | 9 |
| L3 payload 趟 ×2 | 7 各 | **6** 各 | 9 各 |
| L3 結尾塊 | 196 T | 5.75 | — |

- 第 3 層 c 趟用到的 e 的點值，有 24 維（2 個字）在三趟做完時還沒有。這 2 個字要等 154 T 那 14 個小乘法做完才齊，見 `probe_levels.txt` 最後三行。
- 那 14 個小乘法的一邊全落在 e 趟的乘數 q 的線性包裡（24 維），另一邊是 e 趟之前就有的線性資料（24 維）。
  也就是「q 乘上一個已知的 24 位元值」，用 154 T 做（一般的 GF(2^24) 乘法是 99 T）。
- 第 3 層三個除法的被除數（各 24 維）在三趟 x9 做完時就已經是狀態的線性函數（`probe_l2.txt`）。
- 每層成本：d856 是 3(n−4)·42 + 196，我們是 3(n−2)·42；**d856 每層少 56 T**。
- 往上（還原）的趟數和我們一樣：L2 是 x11、x12，L3 是 x9、x10，也就是 n−2 和 n−1（`out/dqi_gen/conv_lift/prescan_passes.txt`）。

### 空 qubit（`out/dqi_gen/port/d856dump2/replay.json` 的 live 下界；`seam_dump`）

| | conversion 期間 live | 上限 | 空 qubit |
|---|---:|---:|---:|
| d856 | 852（除法時 876–877） | 900 | 48 |
| 我們 | 865 = D 36 字 + N 35 字 + carry[12:] 12 + gauge flag 1 | 889 | 24 |

我們多的 13 個：carry[12:] 的 12 個位元都不在 D、N 的 GF(2) 線性包裡（2,048 發），gauge flag 在 2,048 發裡全是 0。

### 改動紀錄

| 編號 | 改了什麼 | 每發 Toffoli | qubit | quick_check | 備註 |
|---|---|---:|---:|---|---|
| 0 | 基準（`ml_tag_fast`，--fast） | 333,294.6（2,048 發平均）；靜態 333,740 | 889 | 0 失敗 | 上一輪已驗證的完整版每發 333,084，官方成本 313.59e9 |
| P1 | `hooks/record_seam.py`（只加標記） | 333,294.6；靜態 333,740 | 889 | 2,048 發 0 失敗 | 探測用，不是改進 |
| — | 「e 少 2 點，殘值用 1 個 GF(2^24) 乘法補」 | 估計每趟 +15 T | 889 | 沒建 | 單位成本算出來一定變貴，所以沒建 |

沒有任何一版比上次驗證過的還便宜，所以沒有跑 `scripts/verify.sh`。

## 重現

```sh
cd /home/grason/code/comp/verify-quantum-circuit
# 1. d856 重播並在第 2、3 層存傾印（約 10 秒，0.5 GiB）；位置 = 95,621,692 + kmx 行號
OFF=95621692; C=""; for L in 749300 759200 775400 786890 802750 815300 818700 825250 832990 837300 848390 872300 878970 889010 897240 906200; do C="$C,$((OFF+L))"; done; C=${C#,}
.venv/bin/python tools/dqi_replay.py out/submit-ours-1/dqi.kmb --out out/dqi_gen/port/d856dump2 \
    --batches 0-7 --group 8 --extra-cuts $C --dump-at $C
# （probe_l2.py 用另一組 7 個點，寫在 out/dqi_gen/port/d856dump/cuts.txt，輸出到 out/dqi_gen/port/d856dump）
# 2. 秩檢定（不到 1 秒）
.venv/bin/python tools/dqi_gen/port/probe_levels.py > out/dqi_gen/port/probe_levels.txt
.venv/bin/python tools/dqi_gen/port/probe_l2.py > out/dqi_gen/port/probe_l2.txt
# 3. 我們這邊 conversion 進入時的 live qubit（建置約 1 分鐘）
.venv/bin/python tools/dqi_gen/build_mliston.py --out out/dqi_gen/port/seam --fast --hook tools/dqi_gen/port/hooks/record_seam.py
.venv/bin/python tools/dqi_gen/port/tagpos.py out/dqi_gen/port/seam/build/dqi.kmb cv_entry     # → 20260491
.venv/bin/python tools/dqi_replay.py out/dqi_gen/port/seam/build/dqi.kmb --out out/dqi_gen/port/seam_dump \
    --batches 0-7 --group 8 --extra-cuts 20260491 --dump-at 20260491
# seam_wires.json 在 out/dqi_gen/port/seam/conf_build/dqi_source/src/
```

最好的建置仍是上一輪的 `tools/dqi_gen` 原樣：889 qubit，每發 333,084 T，官方成本 313.59e9。這次沒有更好的版本。

## 還沒弄清楚、值得下一步做的

- 每層結尾 196 T 那塊在算什麼：「q × 已知 24 位元值」，154 T，產生最多 48 維；另有一個 42 T 的乘法。
  弄懂的話上限約 0.8k T，而且它只讓 live 升 21，放得進我們的 24 個空 qubit。
  要弄懂得先算出每發的語意值（D、N，加上 d856 用哪些 place 和點），再對傾印做線性檢定。工具都在這裡了。
- payload 每趟 9 個乘法只帶來 8 個字的新資訊（e 趟沒有這個現象）。代表 d856 的 payload 多項式比 e 少一個自由度，或其中一個點的乘積可以線性預測。
  我們的 payload 每個乘積都是獨立的：h·c 有 n 個係數，mod m 已知 2 個，剩 n−2 維。
- 頂層：d856 往下時沒有 n = 17 那層（第一個 c 趟就是 x14），field_1_to_field_2 和 prescan 開頭各有一段約 1.5k T 的不規則乘法。
  我們頂層往下要 61 個點乘法（2.56k T），加上兩次除法約 0.95k T。這是 d856 比我們便宜最多、但最不清楚的地方。
