# invsqrt_cxfit：用免費的 CX／X 改相位誤差的搜尋工具

目標：invsqrt 的 rotation 價錢只看「最小餘裕」min_x (tol(x) − |誤差(x)|)。CX 和 X 不用錢，
所以找「不動任何 Toffoli、只插 CX／X」就能讓最小餘裕變大（或讓一個 rotation 可以拿掉）的改法。
基準電路：公開的 e7528f5d（36 qubit，官方成本 60,111.997）。

所有工具都對「全部 3,133,452 個 x」算，最後的數字用整數精確重算。輸出寫在 `out/invsqrt_cxfit/`。

## 檔案

| 檔案 | 做什麼 |
|---|---|
| `ksim.c`、`ksim.py` | 位元切片模擬器（C 核心，第一次用時自動用 gcc 編譯到 `out/invsqrt_cxfit/ksim.so`）。全部 x 模擬一次約 0.4 秒。也提供「原本 vs 編輯後」同步跑的差異追蹤 |
| `margin.py` | 角度的線性規劃（cutting plane），回傳整數精確的最小餘裕 |
| `kind_a.py` | kind (a)：rotation 改作用在幾條線的 XOR 上（取代某個 rotation，或多加一個） |
| `kind_b.py` | kind (b)：前半段插一個 CX／X，後半段自動找還原點；每個候選全 x 驗證 + LP |
| `parity_site.py` | 在固定位置把「1–3 條線的 XOR」打進一條目標線，所有組合都試（用在已知有效的位置：第 6392 條 `CX q13 q24`） |
| `combo.py` | 多個 kind (b) 編輯的組合：線性放鬆的上界、兩兩組合與貪心 |
| `spend.py` | 成對刪 Toffoli（花掉餘裕） |
| `emit.py` | 把編輯套到電路、重解角度、寫出 `.kmb` |
| `peek.py` | 看 `kind_b.py scan` 跑到一半的結果 |

## 常用指令

```sh
B=電路.kmb
# 自我檢查：Toffoli、餘裕、成本（和官方驗證比對）
.venv/bin/python tools/invsqrt_cxfit/ksim.py $B --seeds 3
# kind (a)：單線 / 兩線 XOR
OPENBLAS_NUM_THREADS=1 .venv/bin/python tools/invsqrt_cxfit/kind_a.py $B --out out/invsqrt_cxfit/kind_a_single --workers 8
OPENBLAS_NUM_THREADS=1 .venv/bin/python tools/invsqrt_cxfit/kind_a.py $B --out out/invsqrt_cxfit/kind_a_pairs --workers 8 --pairs
# kind (a) + 先拿掉最小的 rotation（#16），看一個新特徵能不能頂兩個
OPENBLAS_NUM_THREADS=1 .venv/bin/python tools/invsqrt_cxfit/kind_a.py $B --out out/invsqrt_cxfit/kind_a_drop16 --drop 16 --keep 0.32
# kind (b)：掃描除法到移位這一段（可中斷後重跑，會接著做）
OPENBLAS_NUM_THREADS=1 .venv/bin/python tools/invsqrt_cxfit/kind_b.py scan $B --lo 2043 --hi 10577 --min-x 4096 \
    --out out/invsqrt_cxfit/kind_b/div_big --workers 7
.venv/bin/python tools/invsqrt_cxfit/peek.py out/invsqrt_cxfit/kind_b/div_big
# 已知有效位置的多線版本：主除法開頭的 sub-LSB 線 q24
OPENBLAS_NUM_THREADS=1 .venv/bin/python tools/invsqrt_cxfit/parity_site.py $B --p 6395 --t 24 --max-weight 3 \
    --out out/invsqrt_cxfit/parity_6395_q24_w3 --workers 4
# 組合
OPENBLAS_NUM_THREADS=1 .venv/bin/python tools/invsqrt_cxfit/combo.py relax $B out/invsqrt_cxfit/kind_b/div_big
OPENBLAS_NUM_THREADS=1 .venv/bin/python tools/invsqrt_cxfit/combo.py pairs $B out/invsqrt_cxfit/kind_b/div_big
# 成對刪 Toffoli
OPENBLAS_NUM_THREADS=1 .venv/bin/python tools/invsqrt_cxfit/spend.py $B --out out/invsqrt_cxfit/spend
OPENBLAS_NUM_THREADS=1 .venv/bin/python tools/invsqrt_cxfit/spend.py $B --out out/invsqrt_cxfit/spend_pairs --pairs --min-x 4096 --lo 2043
# 輸出電路 + 官方驗證
.venv/bin/python tools/invsqrt_cxfit/emit.py $B 編輯.json out/invsqrt_cxfit/best/invsqrt.kmb
scripts/verify.sh invsqrt out/invsqrt_cxfit/best/invsqrt.kmb --salt a
```

`OPENBLAS_NUM_THREADS=1`：LP 的矩陣運算不要自己開多執行緒，不然 worker 數 × 執行緒數會超過核心數。

## 名詞

- **第一刀**：在位置 p 插入的 `CX c→t`（或 `X t`）。兩個位置之間如果沒有指令「讀 t」或「寫 c」，插哪裡都一樣，只試一個。
- **還原點**：第一刀之後，兩份狀態（原本／編輯後）只剩一兩條線不同、而且差值是其他線的 XOR 的時間點；
  在那裡補幾個 CX／X，之後的軌跡就和原本完全相同。
- **只對大 x 成立（hybrid）**：`--min-x N` 時，取樣只含 x ≥ N。x < N 壞掉的編輯，
  用「小 x 維持基準值」的假設評估餘裕（真的要用還得另外花 Toffoli 把編輯關在大 x 上）。
- **少一個 rotation**：把角度最小的 rotation（#16，權重 2^-36 圈）拿掉後重解 LP。
  餘裕要大於基準的 0.32 倍才划算（少一個 rotation 省 7.3 個 Toffoli-eq，餘裕每減半多 4.6）。

## 記憶體

每個 process < 1 GB（kind_a 約 0.8 GB：33 個 rotation × 36 條線的位元面 465 MB）。沒有用 GPU。

## 2026-12-15 的量測結果（基準 e7528f5d，最小餘裕 3.1877e-12 圈）

| 項目 | 範圍 | 結果 |
|---|---|---|
| kind (a) 單線 | 33 個 rotation × 36 條線，1,200 個不同特徵 | 取代：沒有任何一個到得了基準（2,475 次完整擬合，LP 上界都 < 基準）。多加一個 rotation：最好 ×1.183，成本反而 +223 |
| kind (a) 兩線 | 21,647 個不同特徵 | 取代：沒有（990 次完整擬合）。多加一個：最好 ×1.440（s16⊕q24⊕q29），成本 +174 |
| kind (a) 一個頂兩個 | 先拿掉 #16，1,201 個特徵 | 沒有（320 次完整擬合；拿掉 #16 的基準是 −2.11e-12 圈） |
| kind (b) 單一 CX／X，全部 x | 指令 2043–10577，掃了 29%（隨機抽）後改跑下一列 | 相位有變又沒壞的：0 個在除法列；全部通過的都是移位段的等價改寫 |
| kind (b) 單一 CX／X，只要求 x ≥ 4096 | 同一段，482,429 個第一刀（收工時跑到約 51%，還在背景跑） | 141 種不同的相位函數，全部只對大 x 成立（k ≥ 7，也就是 x ≤ 255 會壞）；最好的 ×0.6055（等於把公開的 +65% 編輯拿掉），其餘都是負的（−1.60 起） |
| kind (b) 多線 XOR 打進 q24 | 位置 6395，1–3 條線，7,806 種 | 380 種相位函數，全部只對大 x 成立；最好 ×0.6055，其餘負的 |
| 組合（相加模型） | 58 個編輯 | 線性放鬆（權重可為分數）上界 ×1.70；兩兩組合的上界最好只有 ×0.256，沒有一組超過基準 |
| 成對刪 Toffoli | 688 個前半段 CCX（貪心）＋ 594 × 約 1,100 個配對（暴力） | 狀態能還原的 73 ＋ 1,585 組，相位沒有一組在容許內；傷害最小的是主除法最後一列 [9005, 12140]，餘裕 ×−64.5 |
| 官方驗證 | 基準重解角度後重新輸出（`out/invsqrt_cxfit/roundtrip/invsqrt.kmb`） | 兩個 salt 都 PASS：60,111.976、60,112.016（基準 60,111.997，差異是抽樣雜訊） |

結論：在這份電路上，免費的 CX／X 編輯（單一、兩線、三線）沒有找到任何能提高最小餘裕或省掉一個 rotation 的改法。
公開的那個編輯（第 6392 條 `CX q13 q24`，還原在第 23790 條 `CX q26 q24`）是這個家族裡目前唯一對全部 x 都成立、又有正面效果的。
