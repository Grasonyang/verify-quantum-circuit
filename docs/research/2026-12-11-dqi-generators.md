> 2026-12-11 研究 agent 寫的報告（原本在 `results/research-2026-12-11/`，那裡不進 git，所以複製一份到這裡）。
> 文中 `/tmp/claude-1000/...` 是暫存區的試跑檔，重開機可能消失；要保留的東西會另開票搬進 repo。

# dqi 公開產生器研究：d856de9b 怎麼來的、還能從哪裡降成本

日期：2026-12-11。範圍：只研究與小規模試跑，沒有改 repo 的程式，沒有 commit。
所有公開資料都當「不可信資料」處理：只用 cat/grep 讀；要執行的程式先讀過、複製到 scratchpad 的新空目錄，用 `python -I` 跑。

---

## 一、白話摘要（先看這段）

1. **d856de9b 的產生器找到了，而且我們重建成功。**
   - 它的祖先 4b572141（Tony Li／Entangled Team）有公開產生器 `tonylica/quantum-ai-32-85306-task-generators`。
   - 在本機重跑，13 秒、1.25 GB 記憶體，產出的 `dqi.kmb` 和 4b572141 **逐位元組相同**（sha256 一致）。
   - 官方驗證（預設 salt，本機 `scripts/verify.sh`）：**PASS，cost 305,041,647,011.3978，0 失敗，每發 T 316,131.22**，和公開總表記錄的 4b572141 數字到小數點都相同。所以「公開產生器 → 本機 kickmix → 官方驗證」這條路是通的。
   - d856de9b 就是 4b572141 的「量子部分幾乎不動」的後代：中間只改了古典的 selector（量子閘不變），加上 10 個 Toffoli 的小修補（見第三節）。
2. **但「產生器」裡沒有 decoder 的原始碼。** 4b572141 的 decoder 是「從已發布電路還原出來的組合語言」（`.kmx` 純文字），作者自己寫明「選公式的上游最佳化程式沒有找回來」。
   好消息是：`.kmx` 是純文字，可以直接改、13 秒重建、再驗證。這比我們之前用 `kmb_edit.py` 改二進位方便很多。
3. **d856de9b 的 Toffoli 花在哪裡**（靜態 318,962；每發平均約 316,112）：
   - 正向（解 key equation、準備資料）約 12.7 萬
   - 逐位置掃描（4,026 個位置各做一次 12 位元「是不是 0」的測試）約 4.8 萬（主迴圈 4,026 × 11 = 44,286）
   - 反向（把前面算的東西還原）約 14.4 萬
   - 掃描已經在理論下限：每個位置 11 個 Toffoli（10 CCX + 1 CCZ）就是「13 個輸入做 AND 再加相位」的最少數。
4. **和 Syed 的 D70（a31716fa，890 qubit、357k T）比**：掃描幾乎一樣（同樣 4,026 個位置）；4b57 系在正向省了約 2.1 萬、反向省了約 2.2 萬，代價是多 10 個 qubit。兩者的正向 Toffoli 區塊結構完全不同。我也建了 ThemBones 的 kit、下載了 ThemBones 的 file A 來比：file A 和 D70 是同一家族（形狀幾乎一樣），kit 是另一種，但**三者都不像 4b57**。所以 4b57 的「解方程那一段」（converter）在公開資料裡沒有原始碼。
5. **失敗率是目前最實在的槓桿。** 公開的 430 個 salt 掃描（markbarney 資料集）顯示：
   - 900 qubit 的 4b57 系每次抽樣平均 0.6–0.77 個失敗 shot，890 qubit 的 D70 系與 901 qubit 的 ThemBones 只有 0.27–0.34。
   - 我們把 d856 已知會失敗的 3 個輸入（B1 w32、B2 w31、A w17）餵給 D70：**D70 全部通過**。所以 B 類失敗是 4b57 系 decoder 自己的問題，不是整個設計的必然。
6. **沒有便宜的 Q 或 T 可以撿。**
   - 把每個 HMR 提前到「最後一次用到之後」：峰值仍是 900，只少了 11% 的「滿 900」指令數；8 個階段都會碰到 900。
   - 找「同一個 AND 算兩次」的重複：307 對，但沒有一對能免費省掉（166 對是「算 → 用 → 還原」，目標 qubit 原本就有資料，不能用量測還原）。
7. **一個不用改電路的策略**：如果期末成績取「兩個入選提交的較好者」，兩個入選提交放兩份不同位元組的 dqi（例如 d856 與它的 re-roll），每次抽樣的期望額外成本從 0.266% 降到約 0.103%（用 markbarney 公開的 B 族 464 列實測成本算的，含少數重複檢查的列）。這比目前任何電路槓桿都大，但要先確認比賽規則。

**實驗清單（依期望收益排序，細節見第六節）**

| # | 做什麼 | 期望收益（dqi 成本） | 時間 | 風險 |
|---|---|---|---|---|
| 0 | 期末兩個入選提交放兩份不同位元組的 dqi（策略，不改電路） | 約 −0.16%（期望值） | 半小時 | 要確認規則 |
| 1 | 用 Tony 產生器（文字 `.kmx`）＋ D70 當對照，定位並修 B 類失敗 | 最多 −0.1%～−0.24%（約 300–750 T 的價值） | 1–3 天 | 高：條件還沒找到 |
| 2 | A 類（weight ≤ 17）門檻降到 16（D70 的水準） | 最多 −0.029%（約 92 T），扣掉修改成本多半是負的 | 半天 | 中 |
| 3 | Q 899：每個碰到 900 的階段各省 1 個 qubit | 每少 1 qubit −0.22%，但 8 個階段都要改、每處預算 < 88 T | 數天 | 高 |
| 已做 | 找 4b57 converter 的原始碼家族（建 ThemBones kit、下載 file A、對 D70） | 結果否定：公開資料裡沒有 | — | — |

---

## 二、名詞（給學習中的人）

- **成本** = R(eps+) × Q² × T。Q 是 qubit 數，T 是每發平均 Toffoli 數，R 由失敗 shot 數決定（0 個失敗 R = 1.19126，每多一個約 +0.46%）。
- 換算：Q 少 1 → 成本 −0.222%，等於省 702 個 T；T 少 1% 等於省約 3,161 個 T。
- **shot／salt**：驗證程式抽 102,400 發（shot）測試；salt 決定抽到哪些測試。公開榜與私人榜各用自己的祕密 salt，所以失敗數是隨機的。
- **MBUC（measurement-based uncompute）**：用 HMR（量測後歸零）加上古典條件的 CZ 修相位，來「還原」一個 AND 的結果，不用再花 Toffoli。
- **key equation／converter**：從 70 個症狀算出錯誤位置多項式的那一段，是 decoder 最貴的部分。
- **gauge（λ、μ）**：古典的 selector 依輸入 M 選兩個 12 位元的值，寫進 E1330 與 E0，讓量子部分少做事、少失敗。量子閘不變，只影響條件分支與失敗率。

---

## 三、d856de9b 的家譜（哪個產生器能重現它）

資料出處：`~/.datasets/vqcc-public/manwithacat-apache-invsqrt/manifest.csv`（公開電路總表，有每個檔的來源與 diff 說明）、
`~/.datasets/vqcc-public/pablodiegoo-google-quantum-compilation-verified-circuits-atlas/x/`（atlas，本次下載）。

| sha 前 8 碼 | 誰 | 做了什麼 | Q | 靜態 T | 每發 T（零失敗成本換算） |
|---|---|---|---:|---:|---:|
| a31716fa | Syed Asad Ali（D70） | 原始 decoder 產生器系（gauge、掃描、cutoff 17、3 pivots 70/69/68） | 890 | 359,597 | 356,981 |
| 3e079631 | Entangled（PA001） | 4b57 的父代，λ-only selector | 900 | 319,028 | — |
| **4b572141** | Tony Li／Entangled | PA001 的 4 個 field 乘法換成 D16 雙線性公式（−56 T） | 900 | 318,972 | 316,131 |
| 6f78ecdd | goodpjw2008 | 3 處 zero-test 刪減（−10 T） | 900 | 318,962 | 316,123 |
| 6f292c66 | The Loose Goose | selector 改用 additive FFT，多 3 個 anchor（只動古典部分） | 900 | 318,962 | 316,112 |
| 3fb3bafb | The Loose Goose | 6 個 anchor 版 | 900 | 318,962 | 316,111 |
| 0af13d33 | goodpjw2008 | 3fb3bafb 的 8 位元組 CX 換序（重抽亂數用，量子內容相同） | 900 | 318,962 | 316,114 |
| **d856de9b** | Kaliden Aiarys（ABHIRUP DAS 轉發） | 0af13d33 上 349 處「guarded」位元組修補，Toffoli 數不變 | 900 | 318,962 | 316,112 |

重點：

- 從 4b57 到 d856，量子部分只少了 **10 個靜態 T**（每發少約 19 T，−0.006%）。其餘進步都在**失敗率**（selector 換新、anchor 變多）。
- 我們確認了 d856 與 4b57 只在古典 selector 不同：兩者都只寫 E0（μ）與 E1330（λ）兩個位置（`gauge_targets.py` 掃整段古典前處理，見第八節）。所以「anchor」是 selector 內部的候選值，不是多改了別的位置。
- 公開資料裡**沒有 6f292c66／3fb3bafb 的 selector 原始碼**：`konradbhopenottaken/qcc-light-mu-selector-dqi` 只有電路（`dqi_6f292c66.kmb.xz`、`dqi_3fb3bafb.kmb.xz`），本次下載到 `~/.datasets/vqcc-public/konradbhopenottaken-qcc-light-mu-selector-dqi/`。
- Kaggle 上搜尋不到 Kaliden Aiarys 的「guarded measurement-based uncompute」產生器資料集。

### 3.1 Tony 產生器的結構（重現 4b572141）

位置：`/tmp/claude-1000/s/074705001606/scratchpad/dl_tony/x/dqi/`（上一輪已下載，Apache-2.0）。

- `build.py`：照 `stages.json` 的順序把各段組起來，交給 kickmix 存成 `.kmb`，最後比 sha256。
- `selector.py`：古典 selector（λ-only）：把輸入 M 映到 4,024 個 12 位元餘數、排序、取眾數當 λ、μ 清 0。
- `arithmetic.py`：4 個 D16 site 的乘法，用「兩個 XOR 形式相乘」的 rank-one 項：每個 site 70 項 + 84 項（每項 1 個 CCX）。
- `decoder/*.kmx.xz`：**還原出來的原生組合語言**（佔 T 的 99.8%）。README 原文：「The upstream optimizer that chose the formulas was not recovered」。

本次重建（指令與結果）：

```
# 程式碼複製到新目錄，只改了兩行：跳過 x86 kickmix 的 sha 檢查（本機是 aarch64 的 kickmix）、比對不符時印出而不是丟例外
R=/tmp/claude-1000/s/074705001606/scratchpad/dqi-runs/tony-4b57
python -I $R/run.py $R/src $R/out/dqi_4b57.kmb
# → MATCH 4b5721411adc239f61fc11c773a2358b75dfe7cb15586efae4f0459c77d77e52
#   69,782,188 instructions；13.4 秒；最大 RSS 1.25 GB
```

官方驗證（本次量，`VERIFY_OUT=<scratchpad> scripts/verify.sh dqi <重建檔>`，預設 salt）：

| 檔 | 結果 | cost | 失敗 | 每發 T | 時間／記憶體 |
|---|---|---:|---:|---:|---|
| 重建的 4b572141 | PASS | 305,041,647,011.40 | 0 | 316,131.22 | 4 分 54 秒／9.08 GB |
| 公開總表的 4b572141（同一個 sha） | PASS | 305,041,647,011.40 | 0 | 316,131 | — |
| d856de9b（我們 3 個 salt，零失敗的那兩次） | PASS | 305,022,845,159／305,023,806,998 | 0 | 316,112 | 5.9–8.9 分／9.03 GB |

d856 在零失敗時比 4b57 低 0.006%（每發少 19 T）。真正的差距在失敗率：d856 我們 3 個 salt 平均 305,490,058,814（其中一個 salt 有 1 個失敗）。

---

## 四、每一段花多少 Toffoli、多少 qubit

把 Tony 產生器各段的長度（`stagemap.py` 數 `.kmx` 行數）對到 d856 的指令位置：d856 的量子部分從 82,247,929 開始，和 4b57 的同一段逐指令相同（#14 已用 `dqi_kmx_diff.py` 確認），所以位置只差一個常數位移 62,263,856。
live qubit 用 repo 的 `tools/dqi_kmb_profile.py` 重算（和 #22 的數字一致：900 的指令共 11,630,718 個、5,824 段）。

| Tony 的階段名 | d856 起點 | 指令數 | 靜態 T（4b57） | 靜態 T（d856） | HMR | 最高 live |
|---|---:|---:|---:|---:|---:|---:|
| 古典 selector（d856 是 additive FFT 版） | 0 | 82,109,346 | 0 | 0 | 0 | — |
| classical_decoder_entry | 82,109,346 | 138,583 | 0 | 0 | 0 | — |
| quantum_decoder_to_field_1（正向主體） | 82,247,929 | 12,419,616 | 90,766 | 90,766 | 12,016 | 900 |
| field 1（D16 乘法） | 94,667,545 | 52,915 | 196 | 196 | 12 | 900 |
| field_1_to_field_2 | 94,720,460 | 831,418 | 2,893 | 2,893 | 271 | 900 |
| field 2（D16） | 95,551,878 | 69,814 | 250 | 250 | 60 | 890 |
| field_2_to_root_1330_phase（正向尾段 + 掃描） | 95,621,692 | 9,093,322 | 77,036 | 77,036 | 43,745 | 900 |
| lambda_phase（古典） | 104,715,014 | 73 | 0 | 0 | 0 | 890 |
| root_1330_phase_to_field_3（反向開始） | 104,715,087 | 4,431,050 | 23,844 | 23,844 | 3,310 | 900 |
| field 3（D16） | 109,146,137 | 19,925 | 208 | 208 | 0 | 899 |
| field_3_to_field_4 | 109,166,062 | 3,053,935 | 14,068 | 14,067 | 1,561 | 900 |
| field 4（D16） | 112,219,997 | 21,410 | 196 | 196 | 12 | 865 |
| decoder_return（反向主體） | 112,241,407 | 19,804,840 | 109,515 | 109,506 | 19,690 | 900 |
| 合計 | | 132,046,295 | 318,972 | 318,962 | | 900 |

用「條件 CCZ 的密集區」切出掃描，三大段（靜態 T）：

| | 正向 | 掃描 | 反向 | 合計 |
|---|---:|---:|---:|---:|
| d856de9b（900 q） | 126,866 | 48,029 | 144,067 | 318,962 |
| a31716fa D70（890 q） | 147,894 | 45,834 | 165,869 | 359,597 |
| 差 | −21,028 | +2,195 | −21,802 | −40,635 |

（掃描邊界用 CCZ 間距切，前後各有幾千 T 的模糊；#22 用另一種切法得到 124.5k／47.7k／146.7k，結論相同。）

### 4.1 掃描（point test）已在下限

d856 的一個 point test（`f2root.kmx` 第 4,116,139 行附近）：

- 先用古典條件的 CX 把 12 個 qubit 組成「這個位置的 12 位元值」，X 翻轉後，用 10 個 CCX 串成 AND 鏈，最後 `CCZ q261 q115 q313` 把「12 位元全為 0」且「相位位元 q313 = 1」的相位加上去。
- 之後由上往下 HMR 還原鏈上的 10 個 qubit，每個配一個古典條件的 CZ 修相位（MBUC）。
- 13 個輸入的 AND 相位最少要 11 個 Toffoli 類閘，所以 **每個位置 11 T 已是下限**。要再省只能少測幾個位置（4,026 = 4095 − 69，那 69 個是 gauge 消掉的位置）。
- 鏈上 10 個 qubit 必須同時存在：還原第 k 個時，修相位的 CZ 要用到第 k−1 個。這就是掃描期間「常駐 890 + 10 = 900」的原因。

### 4.2 qubit：沒有「免費」的 899

`eager_live.py`：假設每個 HMR 都提前到該 qubit 最後一次被用到之後（量測和其他 qubit 上的閘可交換，所以這是合法的重排），重算 live 峰值：

| 版本 | 峰值 | 滿 900 的指令數 | 滿 900 的段數 |
|---|---:|---:|---:|
| 原樣（等於 #22） | 900 | 11,630,718 | 5,824 |
| HMR 全部提前 | 900 | 10,347,301 | 5,025 |

提前之後 8 個階段仍然碰到 900（正向主體 1.64M、field 1、field_1_to_field_2、正向尾段、掃描 2.03M、反向開頭、field_3_to_field_4、反向主體 4.90M 個指令）。
要降到 899，這 8 處每處都要改寫，而且全部加起來只能多花 702 T，平均每處不到 88 T。這和 #13 的結論一致，現在多了「重排也救不了」的證據。

### 4.3 T：沒有「免費」的重複計算

`valnum.py`：對每個 Toffoli 記下兩個控制 qubit「目前是第幾版」（每次被寫就換版），找控制完全相同的 Toffoli 對：

- 307 對，全是 CCX。
- 0 對能把第二個 CCX 換成 CX（第一個乘積早就被改掉了）。
- 166 對是「算 → 當控制用 → 再算一次還原」，但目標 qubit 在第一次計算前都不是 0（有資料），所以不能用 MBUC 取代還原。
- 4b57 的重建檔結果完全相同（這些位置沒被後來的公開修補動過）。

也就是說，公開社群已經把這條線的局部最佳化挖得差不多了（4b57 → d856 總共只省 10 個靜態 T）。

---

## 五、失敗率：目前最實在的槓桿

### 5.1 公開的 430 個 salt 掃描

資料：`markbarney/vqcc-decoder-private-salt-odds`（本次下載到 `~/.datasets/vqcc-public/markbarney-vqcc-decoder-private-salt-odds/x/summary.csv`、`salt_results.csv`；每列是一次完整的 102,400 發官方驗證）。

| 檔 | Q | 每發 T | 平均失敗數/次 | 有失敗的比例 | 期望額外成本 | 兩次取較好 |
|---|---:|---:|---:|---:|---:|---:|
| E（4b572141） | 900 | 316,131 | 0.772 | 53% | 0.337% | 0.142% |
| H | 900 | 316,121 | 0.723 | 52% | 0.317% | 0.135% |
| D（6f78ecdd） | 900 | 316,123 | 0.665 | 47% | 0.301% | 0.116% |
| **B（6f292c66 系，d856 同族）** | 900 | 316,112 | **0.595** | 46% | **0.266%** | **0.103%** |
| G（未知來源） | 890 | 327,946 | 0.272 | 23% | 0.119% | 0.024% |
| A（D70 paired-plain） | 890 | 356,677 | 0.307 | 27% | 0.139% | 0.034% |
| F（ThemBones file A） | 901 | 343,998 | 0.338 | 28% | 0.156% | 0.038% |

（「兩次取較好」是我用 `salt_results.csv` 的實測成本分佈算的：兩次獨立抽樣取較低者的期望。檔名字母是 markbarney 隨機給的，不公開對照；括號裡的 sha 是我用 Q 與每發 T 對公開總表推測的：E = 316,131 對 4b57、D = 316,123 對 6f78ecdd 很確定；B 是 6f292c66 或 3fb3bafb 之一。）

讀法：

- selector 換新（E → B）讓失敗數從 0.77 降到 0.60，所以有一部分失敗跟 gauge（也就是跟 M）有關。
- 但 4b57 系還是比 D70 系多約 0.3 個失敗/次。

### 5.2 本次實驗：把 d856 的失敗輸入餵給 D70

用 repo 的 `tools/dqi_make_shots.py` 造一批 256 發：#22 找到的 3 個失敗輸入（B1 w32、A w17、B2 w31），加上 weight 1–20 各 5 發、官方分佈 100 發。用 `tools/dqi_replay.py --shots-npz` 分段重播（RSS < 300 MB）：

| 電路 | 3 個已知失敗 | weight 1–16 | weight 17 | 其他（w18–35） | 每發 T |
|---|---|---|---|---|---:|
| d856de9b | 3 個全失敗 | 全失敗（80/80） | 全失敗（6/6） | 0 失敗 | 316,108 |
| a31716fa（D70） | **3 個全通過** | weight 2 通過，其餘全失敗（75/80） | **全通過** | 0 失敗 | 356,986 |

結論：

- **B 類失敗只在 4b57 系 decoder 出現**，D70 處理同樣的錯誤圖樣沒有問題。所以這是 4b57 decoder 某一步的「一般情況假設」，不是 DQI 解碼本身的限制。
- A 類門檻：4b57 系是 weight ≤ 17，D70 是 ≤ 16。P(w ≤ 17) × 102,400 = 0.079，P(w ≤ 16) × 102,400 = 0.016，差 0.063 個失敗/次，約 0.029%（92 T 的價值）。
- 兩個 decoder 的正向 Toffoli 區塊結構完全不同（第七節），所以不能直接把 D70 的某一段搬過來修 B 類。

---

## 六、具體實驗（依期望收益排序）

共同準備：

```
free -g                                   # 確認可用 ≥ 16 GB
R=/tmp/claude-1000/s/074705001606/scratchpad/dqi-runs
# Tony 產生器的可改副本：$R/tony-4b57/src（.kmx.xz 可用 xz -dc 解開成文字、改完再 xz 壓回）
python -I $R/tony-4b57/run.py $R/tony-4b57/src <out.kmb>   # 13 秒、1.25 GB
scripts/verify.sh dqi <out.kmb> --salt <salt>              # 官方驗證：約 9.3 GB、6–9 分鐘，一次一個
```

### 實驗 0（策略，不改電路）：兩個入選提交各放一份 dqi

- 做法：期末兩個入選提交，invsqrt 與化學相同，dqi 用兩份**位元組不同但量子內容相同**的檔（例如 d856 與它加一個 INFO_TAG 的 re-roll，ThemBones 的 `midprize_nb_reroll.py` 就是做這個）。私人 salt 對兩份檔會抽到兩組獨立的測試。
- 期望收益：B 族單次期望額外成本 0.266% → 兩次取較好 0.103%，**約 −0.16%**。
- 前提：比賽最終成績取「入選提交中較好的一個」（Kaggle 慣例，但要到規則頁確認）；而且兩個入選位置原本就沒有其他更好的用途。
- 時間：半小時。記憶體：不用跑模擬。

### 實驗 1：定位並修 4b57 系的 B 類失敗

- 為什麼現在值得重試：#14 卡在「沒有原始碼、不知道條件」。這次多了三樣東西：
  1. Tony 產生器：decoder 是可讀的文字組合語言，改完 13 秒重建、sha 可控。
  2. D70 是一個「會通過同樣輸入」的對照組。
  3. 公開的 salt 掃描給了失敗率的基準（B 族 0.595/次）。
- 步驟：
  1. 用 `tools/dqi_replay.py` 多跑幾個 salt（每個約 6 分鐘，RSS 1.2–2.3 GB），收集 ≥ 20 個 B 類輸入。也可用 `dqi_make_shots.py` 對已知 B1 做「乘常數／換位置」變體擴充。
  2. 用 `tools/dqi_probe.py span` 對每個 B 類例子二分到單一指令（#14 已做到 50 個指令內：B1 在 92,025,600–92,025,650）。對照 Tony 的 `quantum_decoder_to_field_1.kmx`（d856 位置 − 82,247,929 = 該檔的行號）。
  3. 找出所有 B 類例子共同的「被假設不為 0 的量」。
  4. 在 `.kmx` 加「偵測到退化就走備援」的修補，重建，先用 replay 跑 B 類語料（幾分鐘），再官方驗證 3 個 salt。
- 期望收益：B 類約占 0.25–0.45 個失敗/次 → 全修好約 −0.1%～−0.2%；預算：修補本身每發要少於約 470–750 T 才划算，而且不能增加 qubit（那一段已經滿 900）。
- 時間：1–3 天。風險高：條件可能需要額外的 qubit。

### 已做（本次）：找 4b57 converter 的原始碼家族——結果否定

- 理由：如果 4b57 的 converter 有原始碼，實驗 1 就能看程式找條件。Entangled 的 notebook 提到 ThemBones，ThemBones 的 kit 是完整 Python 原始碼（`danishlynxthembones/.../dqi/kit/kv_unfused5/`，322 個 .py）。
- 做法：
  - 把 kit 複製到 scratchpad，用 `python -I kit/build.py` 建出 kit 的 q26 decoder：2 分 30 秒、3.4 GB，Q 900、靜態 T 457,849（sha256 207e38fa…）。
  - 下載 ThemBones 的 file A（`danishlynxthembones/vqcc-thembones-milestone-set` 的 `set/dqi_fileA.kmb`，sha256 2c043a9a…，901 q、靜態 T 371,577）。
  - 三者都用 `tools/dqi_kmb_profile.py` 剖面，比 Toffoli 區塊的形狀（第七節）。
- 結果：
  - file A 的正向：170、708、2,421、30 個 42-T 小塊、61,290-T 大塊、再接 665、707、749… 遞增。和 D70（29 個 42-T、61,570-T 大塊、再接遞增）是同一家族。
  - kit q26：170、708、1,246、1,784… 每塊加 538 的遞增序列，又是另一種。
  - 4b57／d856：267-T 小塊、11,208、4,644、99／594 交替、30,681-T 大塊。**和上面三種都不像。**
  - 三個檔的掃描都是 44,275–44,286 T（4,025 或 4,026 × 11），掃描與 gauge 是共同祖先留下來的。
- 結論：4b57 的 converter 是 Entangled 自己的（或未公開來源），公開資料裡沒有原始碼。實驗 1 只能在組合語言層做。

### 實驗 2：A 類門檻 17 → 16

- 收益上限 0.063 個失敗/次 ≈ −0.029% ≈ 92 T。上游紀錄每降一格約多 105 T（#14），所以多半不划算。只在 #1 改到同一段、順便能免費做到時才做。

### 實驗 3：Q 899

- 第 4.2 節顯示要在 8 個階段各省 1 個 qubit，總預算 702 T。除非某種改寫（例如掃描鏈改用不需要同時持有 10 個中間值的還原方式）能在多個階段重複套用，否則不建議。

### 不建議做的

- 古典 selector 再調（更多 anchor）：d856 已經是 6 anchor 系；#14 的 9 個 d856 失敗裡有 8 個與 M 無關（A/B 類），selector 能再救的很少。
- 局部 peephole（zero-test 刪減、值編號）：第 4.3 節找不到免費的；公開社群在這條線上總共只再挖到 10 個 T。
- 換成 890 的 G 檔：失敗率低但 T 多 11.8k，期望成本 309.8e9，比 B 族的 305.8e9 差 1.3%。

---

## 七、其他公開產生器的對照

| 資料集 | 產出 | Q | 每發 T | 能重建？ | 和 d856 的關係 |
|---|---|---:|---:|---|---|
| tonylica/quantum-ai-32-85306-task-generators | 4b572141 | 900 | 316,131 | **本次逐位元組重建** | 直系祖先；decoder 是還原的組合語言 |
| syed3000/vqcc-own-circuit-portfolio（dqi_generator v17） | a31716fa（stack100）／paired-plain 356,677 | 890 | 356,981 | 作者紀錄可（本次沒跑，需要 5.5 GB 磁碟） | 掃描、gauge、cutoff 17 同源；converter 不同 |
| leotang09/vqcc-t7421-eligible-generators | Syed v15 paired-plain + INFO_TAG | 890 | 356,677 | 包裝 Syed 的 build | 同上 |
| mliston/vqcc-milestone-generators-32-30740 | 3c03fa53 | 889 | 333,238 | 作者紀錄 byte-exact（4–8 分鐘） | 自己的 compiler，建在 ThemBones kit 之上 |
| danishlynxthembones（ThemBones） | file A 2c043a9a | 901 | 343,998 | chain 沒有重跑紀錄；kit 本次可建（q26，900 q、457,849 靜態 T） | 和 D70 同家族；converter 不像 4b57 |
| manwithacat/vqcc-own-circuit-generators | ob-d9-r4 等 | 903+ | 1,305,850 | 可（1 分鐘、3.5 GB） | 教學用，成本是 d856 的 4 倍 |
| konradbhopenottaken/qcc-light-mu-selector-dqi | 6f292c66、3fb3bafb（只有電路） | 900 | 316,111 | 沒有原始碼 | d856 的 selector 來源 |

D70（a31716fa）與 d856 的正向 Toffoli 區塊（間隔 > 8,000 個指令就切開）：

- D70：先是 29 個 42-T 的小塊，接著一個 61,570-T 的大塊，然後是每次多 42 T 的遞增序列（35、462、…、1,512），看起來是逐步升次的疊代。
- d856：一連串 267-T 小塊、11,208、4,644、3,268、6,445，然後 99／594 交替的序列，接著 **92.08M 的 30,681-T 大塊（B 類失敗就從這裡開始）**、96.3–96.8M 的 9,594 與 17,322 兩塊。

- ThemBones file A：170、708、2,421、30 個 42-T、61,290-T 大塊、再接 665、707、749… 遞增（和 D70 同家族）。
- ThemBones kit q26：170、708、1,246、1,784… 每塊加 538。

4b57 和其他三者形狀完全不同，所以 4b57 的 converter 不是從 D70 或 ThemBones 改出來的。D60 的紀錄（`.../carbon_d60/README_DESIGN60.md`）寫 D70 系 converter 約 119k T（正反合計），其餘約 246k 是 key、extraction、CRT、padding、掃描、gauge。

---

## 八、本次的檔案與指令（都在 scratchpad，沒有寫進 repo 的程式）

- 產生器重建：`/tmp/claude-1000/s/074705001606/scratchpad/dqi-runs/tony-4b57/`（`src/` 是修改過兩行的副本，`run.py` 是包裝，`build.log`，`stagemap.py`／`stagemap.json` 是各段長度與 T）
- 官方驗證輸出：`/tmp/claude-1000/s/074705001606/scratchpad/dqi-runs/verify_4b57/dqi.json`
- d856 與 D70 的靜態剖面：`.../dqi-runs/prof_d856/`、`.../dqi-runs/prof_a317/`（repo 的 `tools/dqi_kmb_profile.py`，各 6–8 秒、855 MiB）
- 階段對照：`.../dqi-runs/stage_d856.py`
- HMR 提前的 live 分析：`.../dqi-runs/eager_live.py`、`eager_d856.npz`（5 秒、< 4 GiB）
- 重複乘積搜尋：`.../dqi-runs/valnum.py`（2 秒、1.27 GB）
- gauge 寫入位置：`.../dqi-runs/gauge_targets.py`
- 失敗輸入對照：`.../dqi-runs/failx/`（`shots_known.npz`、`a317/replay.json`、`d856/replay.json`）
- ThemBones kit 試建：`.../dqi-runs/thembones-kit/`（`kit/` 是複本，`out/tb_q26.kmb`、`build.log`）；剖面 `.../dqi-runs/prof_tb/`、file A 剖面 `.../dqi-runs/prof_fileA/`
- 本次新下載（新空目錄，只讀）：
  - `~/.datasets/vqcc-public/konradbhopenottaken-qcc-light-mu-selector-dqi/`
  - `~/.datasets/vqcc-public/pablodiegoo-google-quantum-compilation-verified-circuits-atlas/`
  - `~/.datasets/vqcc-public/markbarney-vqcc-decoder-private-salt-odds/`
  - `~/.datasets/vqcc-public/danishlynxthembones-vqcc-thembones-milestone-set/set/dqi_fileA.kmb`（只下載這一個檔）

數字出處標記：「本次量」= 我在上述目錄實際跑出來的；「公開表」= manifest.csv／atlas／markbarney 的數字；「#N」= repo 的 GitHub issue。
