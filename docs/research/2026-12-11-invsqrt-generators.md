> 2026-12-11 研究 agent 寫的報告（原本在 `results/research-2026-12-11/`，那裡不進 git，所以複製一份到這裡）。
> 文中 `/tmp/claude-1000/...` 是暫存區的試跑檔，重開機可能消失；要保留的東西會另開票搬進 repo。

# invsqrt：公開產生器研究（2026-12-11）

## 白話摘要

- **目前公開最佳的 36 qubit 電路（19ac00a3）沒有產生器。** 它是從「產生器做出來的 39 qubit 電路」一路**手工修改**出來的：
  - maoxin123 先把它壓到 37 qubit，再壓到 36 qubit；
  - Shieh、goodpjw2008、Özer 接著改相位修補的方式。
  - 這幾步只公開了成品檔，沒有公開程式。
- **公開的產生器只有三個，都比較寬：**
  - ThemBones：39 qubit，63,035.5，family C 的源頭；
  - syed3000：43 qubit，72,440；
  - manwithacat 的 Newton 法：219 qubit，3.33M。
- **沒有人公開過 35 qubit 以下的 invsqrt。** manwithacat 收集的 166 個公開 invsqrt 電路裡，最窄的就是 36 qubit。
- **ThemBones 產生器在 GB10 上能跑，而且跑出來和原檔逐位元組相同。** 5 分鐘產生出 50f0140e（39 qubit），官方驗證 PASS，成本 63,035.53。
  - 這代表我們第一次有了「可以改設計、重新產生」的 family-C 基底。
  - 但它的寬度固定在 39：把寬度上限 `cap` 調低（38～35），產生器會在三個寫死的階段直接中止。
- **把 ThemBones 的電路後處理工具套到 19ac00a3，什麼也省不到：**
  - 仿射化簡 0 個；
  - 公開改寫（P2、c3、c2、c3q）0 個；
  - 用量測丟掉再重建 qubit 的方法降到 35 qubit 失敗：就算多花 238 個 Toffoli，仍有 65% 的峰值指令壓不下來；
  - 每多給 1 個 qubit 只省 1～2 個 Toffoli，所以用 37 qubit 換 Toffoli 也不划算。
- **結論：** 要贏過 60,128，已經不能靠後處理。要嘛把 maoxin 從 39 壓到 36 的手法變成產生器的修改，再疊上 Entangled 的 39q 改進；要嘛自己寫一個新的除法核心。

---

## 1. 公開設計 family 與數字

資料來源：`~/.datasets/vqcc-public/manwithacat-apache-invsqrt/manifest.csv`（166 列 invsqrt，本機官方驗證，預設 salt）。C = cost/Q，即每 shot 的 Toffoli + T/4（含 rotation）。

| Q | 代表電路 | cost | C | 每 shot Toffoli | rotation | 設計／來源 | 有產生器？ |
|---:|---|---:|---:|---:|---:|---|---|
| 36 | 19ac00a3（Özer；1e3077c3 只是位元組變體，60,127.73） | 60,127.79 | 1,670.2 | 1,433.25 | 33 | family C；maoxin123 c52e0b94 → Shieh c04bf1d0 → goodpjw 4c903fac → Özer | 否（只有成品） |
| 37 | fb9f8e5a／af767af2（maoxin123） | 60,639.9 | 1,638.9 | 1,401.875 | 33 | family C 37q | 否 |
| 37 | d2148a7c（Rithvik，Shut up and Calculate） | 60,955.3 | 1,647.4 | 1,406.3 | 56 | 「結構和 ThemBones 不同」，rotation 分兩段穿插在算術裡 | 否（outputs-only） |
| 39 | 68eb8c13（Entangled，經 Areeb Ali 公開） | 61,696.2 | 1,581.9 | 約 1,339.9 | 32 | ThemBones 設計整體重新產生（除法丟掉 s3） | 否 |
| 39 | 50f0140e（mliston = ThemBones + Almond LEND29） | 63,035.5 | 1,616.3 | 1,378.9 | 33 | family C 原型 | **是**（ThemBones 產生器 + 1 個 patch） |
| 39 | c639a045（ThemBones） | 63,055.0 | 1,616.8 | 1,379.4 | 33 | 同上 | **是** |
| 43 | 70fe5f79（syed3000） | 72,440.4 | 1,684.7 | 1,436.1 | 34 | Syed 的 Fusion 線（root12 + 25-bit 除法） | **是** |
| 44 | fb9870a7（Özer） | 74,324 | 1,689 | — | — | — | 否 |
| 46 | a4d46b17（maoxin123） | 78,674 | 1,710 | — | — | — | 否 |
| 62 | 9c708f7b（Panoras／WCao24） | 93,555 | 1,509 | — | — | 44-CSWAP 正規化線 | 否 |
| 219 | kr-nr0235-newton（manwithacat） | 3.33M | — | 14,948 | — | Newton 法 | 是 |

觀察：
- **Q 主導一切。** 62q 那條線的 C 只有 1,509，比 36q 的 1,670 還低，但 Q 多了 26 個。
- **從 39 壓到 36 的代價：** C 從 1,616.3 漲到 1,670.2（+54），但 Q 少 3 個，總成本降 4.6%。
- **Entangled 的 39q 比 ThemBones 便宜 34 C。** 如果能用同樣的手法壓到 36，大約是 C ≈ 1,636、cost ≈ 58.9k（−2.1%）。
  - #39 已證實只移植幾列做不到，要整段重新產生。
  - 現在產生器能跑了，但 39→36 那一步沒有程式。
- **一個巧合（推論）：** maoxin 的 37q fb9f8e5a 每 shot 1,401.875 Toffoli，跟 ThemBones 產生器 emit 出來、還沒經過後處理的電路（e_real，40 條線）完全一樣，都是 1,401.875。
  - 看起來 maoxin 是拿 ThemBones 產生器的 emit 去壓寬度，放棄了需要寬度的後處理（1,401.9 → 1,378.9 這 −23）。
  - 但光靠重新排序與重新標號做不到 37：emit 做完 alap 之後，寬度 ≥ 39 的指令仍有 2,473 條。
  - 所以 maoxin 還有沒公開的程式修改。這是最值得追的線索（實驗 1）。
- **≤ 35 qubit：** 公開資料裡沒有，也沒有人宣稱過。之前的外部研究（`results/research-2026-12-10/invsqrt-external-research.md`）查過 Kaggle、GitHub、arXiv，結論相同。

## 2. 公開產生器怎麼跑

### 2.1 ThemBones（family C，39 qubit）——已在 GB10 重現
- **原始碼：**
  - `~/.datasets/vqcc-public/danishlynxthembones-vqcc-thembones-milestone-generators/invsqrt/`
  - `src_s18_srcM/`：產生器本體；
  - `tools/`：184 個工具；
  - `cfg/cfg_M.json`：設定。
- **最方便的入口：** mliston 的包裝 `~/.datasets/vqcc-public/mliston-vqcc-milestone-generators-32-30740/generators/invsqrt/rebuild.sh`。它把 ThemBones 的檔案原封不動複製到工作目錄，套用 LEND29 patch（`recipe/sp/x0g8.py`），自己重建缺的 m9dev.json，最後比對 sha256。
- **管線**（`tools/f9_i1_stack.sh`）：
  1. emit（`r64_inv_stack_xcrun.py`，產生 40 條線）；
  2. ghost_early、xpair、relabel，降到 39 條線；
  3. 仿射 pass（−19 Toffoli）；
  4. post-chain：pubfull → service（affine、squeeze、links + hop）→ pubfull → T 摺疊；
  5. R91 split-debt；
  6. 全部 x 的精確證明。
- **本次在 GB10 的做法**（全部在 `/tmp/claude-1000/s/074705001606/scratchpad/invsqrt-runs/`）：
  - bwrap 在這台機器上不能用（`RTM_NEWADDR: Operation not permitted`／`uid map: Permission denied`），所以用 `--no-sandbox` 加 `env -i`。
  - 之前先讀過腳本：除了沒啟用的 `VERIFY=1` 分支會 ssh 到他們的機器，沒有任何網路呼叫；所有寫入都在 `--out` 底下。
  - 需要有 numba 的 Python 3.13：用 uv 在 scratchpad 建了 `venv-numba`（numba 0.68.1、numpy 2.5.5、scipy 1.18.1）。
  - 比賽資料附的 `kickmix.so` 是 x86-64，在 aarch64 上不能載入。改做一個 `official/kickmix/` 目錄，放 repo `.venv` 裡的 PyPI 版 `kickmix.cpython-313-aarch64-linux-gnu.so`。
  ```bash
  R=/tmp/claude-1000/s/074705001606/scratchpad/invsqrt-runs
  env -i PATH=/usr/bin:/bin HOME=$R/tb-gen LANG=C.UTF-8 \
    bash $R/tb-gen/kit/invsqrt/rebuild.sh --official $R/official \
      --python-gen $R/venv-numba/bin/python --out $R/tb-gen/w1 --cpu 3 --no-sandbox
  ```
- **結果：**
  - 310 秒（單核）跑完，`MATCH 50f0140e…`，和原檔逐位元組相同；
  - 官方驗證 `scripts/verify.sh invsqrt`：**PASS，63,035.528**（58 秒，525 MB）。
  - 結果檔：`/tmp/claude-1000/s/074705001606/scratchpad/invsqrt-runs/verify/tb50f/invsqrt.json`
- **可以調的旋鈕**（`cfg_M.json`）：
  - `m: 7`（maoxin 描述 36q 時說的「m = 7, R = 0」就是這套術語）；
  - `cap: 39`（寬度上限，決定加法器用 Gidney、窄版、分段還是 Cuccaro）；
  - 環境變數 `I39_CAPS="TAG=cap,..."` 可以分階段設寬度；
  - `FCGEN="7,3,0;9,3,1"`；
  - 以及 h1c、w22ret、m7progs 等程式表。
- **寬度掃描**（本次做的，`tb-gen/capsweep.sh`，每次 emit 約 1～3 分鐘）：

  | 設定 | 結果 |
  |---|---|
  | cap 39 | emit 1,401.38 Toffoli，40 條線（套了 LEND29） |
  | cap 38／37／36／35 | `AssertionError: no schedule within 1 temporaries`，卡在 H1 階段（`invsqrt_fc2_patch_h1c.py` 的 sword table） |
  | cap 38／37／36，`I39_CAPS=H1=39` | 卡在 row 24 的 undo：`row 24 skipE: undo needs two clean wires` |
  | 再加 `MAIN=39,MAIN2=39` | 卡在 END：`endpoint lanes`（`invsqrt_fk_epkit.py`） |

  → 產生器有好幾個階段寫死在 39 寬度，降寬要逐階段改程式碼。

### 2.2 syed3000（Fusion 線，43 qubit）
- **原始碼：** `~/.datasets/vqcc-public/syed3000-vqcc-own-circuit-portfolio/invsqrt_generator/invsqrt_generator/`
- **跑法：** `python -B build.py --out DIR`（CPython、NumPy、SciPy、kickmix，不需要 numba）。
- **結果：** 43 qubit，34 rotation，每 shot 1,436.09 Toffoli，cost 72,440.35。設計和 family C 不同（12-bit root、64-bin 係數內插、25-bit 除法）。
- 本次沒有跑：43q 比 36q 貴 20%，就算做出結構上的改進也追不回來。

### 2.3 其他
- **leotang09：** 直接用 ThemBones 管線（關掉 m9 device），沒有新設計。
- **manwithacat：** 只有 219q 的 Newton 法產生器。`manwithacat-apache-invsqrt/` 只有三個成品檔（19ac00a3、c639a045、68eb8c13）。
- **maoxin123、Shieh、goodpjw2008、Özer、Rithvik、Entangled：** 都只有成品，沒有產生器。

## 3. 搜尋與後處理工具：哪些能在 GB10 上跑久一點

| 工具 | 在哪 | 做什麼 | 套到 19ac00a3 的結果（本次實測） |
|---|---|---|---|
| `invsqrt_pp_width.py` | ThemBones tools | 真正的峰值寬度（只重新標號能降到多少） | 36；寬度 36 的指令 4,225 條、≥35 的 9,565 條（68eb：39 寬的 2,660 條） |
| `invsqrt_pp_affine.py` | 同上 | Toffoli 的乘積是否落在線的仿射空間（可換成 CNOT） | **0 個** |
| `invsqrt_pp_pubrw.py`／`pubpass`／`pubc3q` | 同上 | P2、c3、c2、c3q 等公開的精確改寫 | **全部 0**；有 27 對「相同乘積」，但中間沒有空線可以放 |
| `invsqrt_pp_squeeze.py` | 同上 | 少 1 條線：在峰值處用量測丟掉閒置值，之後用 CNOT 或 1 個 CCX 重建，再重新配置線 | 只用仿射重建：**NO CHILD**（22 個候選，只蓋掉 52／4,225 條峰值指令）；全開模式見 §3.1 |
| `invsqrt_pp_links.py` + `invsqrt_fc_s7hop.py` | 同上 | 把乘積留在空線上，下次就不用重算 | 36 寬：563 對可連結，但 0 對中間有空線。假裝多 1／2／4／8 條空線：只省 **2／4／6／10** 個 Toffoli |
| `invsqrt_pp_alap.py` | 同上 | 計算延後、量測提前 | 檢查失敗（見下面的限制） |
| `search/window_search/` | syed3000 | 用 LLM 在 ≤ 14 qubit 的局部窗口找更便宜的改寫 | 沒跑；在 q43 上試了 136 個窗口，合計只省 1.0 Toffoli |
| `search/evolve_cuts/` | syed3000 | q43 專用的進位 pebble game、死 CCX 付款、係數表搜尋 | 沒跑；寫死 q43 的列號，不能直接搬 |

**限制：** ThemBones 的模擬器（`invsqrt_pp_sim.py`）只用 1 個 XOR 位元追蹤 Z 型相位，不追蹤 Z_POW。19ac00a3 有 9 個「受條件控制的 S/T 型 Z_POW」（goodpjw 和 Shieh 的延後相位修補），所以：
- 拿 19ac00a3 跟它自己比，隨機量測結果下的相位會在 1,428,479 個 x 上「不同」（工具：`tb-pp/gphase.py`）；
- 這些工具的檢查在 19ac00a3 上一律 FAIL，不能拿來認證任何修改。
- 上表「0 個」的數字來自檢查之前的統計，不受影響。要在 19ac00a3 系列上用這套工具，得先把相位改成 mod 8 追蹤。

### 3.1 squeeze 全開模式（SQ_P1/P2/SMALL/P1X/EARLY，SQ_MAXCCX=45）
約 40 分鐘（單核，約 100 MB）。日誌在 `/tmp/claude-1000/s/074705001606/scratchpad/invsqrt-runs/tb-pp/out/sq35_all.log`。

- 6,977 段閒置區間跨過峰值，其中 618 段能精確重建：22 段用仿射、596 段用 1 個 CCX。另外試了 16,164 個「提早重建」點，多出 61 段。
- greedy 選了 246 段（238 段要 CCX，等於 **+238 Toffoli**），仍有 **2,757／4,225** 條峰值指令沒蓋到，結果是 NO CHILD。
- 換算：35q 的損益平衡只允許 +47.7 Toffoli-eq/shot，這條路差了一個數量級以上。這和 #16 的結論（36 寬的段每 shot 進入 311.9 次）一致：**用量測丟值再重建，把 19ac00a3 壓到 35q 不可行。**

## 4. 實驗清單（依期望收益排序）

只有 1、2 有機會贏過 60,128。3～5 是工具或反證，幫忙決定要不要投入 1、2。全部是單核、< 2 GB 的工作，在 GB10 上可以做（遵守 `free -g` 的規則）。

### 實驗 1：找出 maoxin 從 39 壓到 37、36 的手法，做成 ThemBones 產生器的 patch
- **期望：**
  - 單獨做只是重現 60.6k（37q）或 60.1k（36q）。
  - 價值在於之後可以把產生器層級的改進疊上去：Entangled 的 −34 C、post-chain 的 −23 Toffoli（maoxin 37q 放棄了這部分）。
  - 樂觀估計 36q、C ≈ 1,620–1,640，cost 58.3k–59.0k（−1.9% 到 −3.0%）。
- **做法：**
  1. 從 manwithacat 的公開電路 dataset（Kaggle `manwithacat/vqcc-apache-public-circuits`，manifest 的 `output_path` 欄）下載 maoxin 的 75e43352、6709af70、fb9f8e5a（37q）與 c52e0b94（36q）。需要使用者同意下載。
  2. 用 `tools/invsqrt_kmb_diff.py`（#39 的工具）對 `tb-gen/w1/m9r/e_real/invsqrt.kmb` 做逐區塊比對：ThemBones 沒經過後處理的 emit，1,401.875 Toffoli，和 fb9f8e5a 完全相同。
  3. 找出 40→37 動了哪些區塊。目前已知產生器會在 H1 sword table、row-24 undo、END lanes 這三處卡住，可以從這裡開始看。
- **時間與資源：** 下載與比對半天。改寫產生器 1～3 天。每次 emit 1～3 分鐘，完整重建 5 分鐘，官方驗證 1 分鐘。記憶體 < 1 GB。
- **判死條件：** 如果 fb9f8e5a 跟 e_real 的差異不是區塊級的線重新指派（例如整段 END 重寫），而且找不到規律，就停。

### 實驗 2：在產生器裡重做 Entangled 的 39q 改進（除法丟掉 s3，加上上游與 HO 一起換參數）
- **期望：** 39q 本身贏不了 60,128（61.7k）。它是實驗 1 成功後要疊上去的那 −34 C（約 −2%）。#39 已證實只改幾列不行，所以必須在產生器裡改。
- **做法：**
  1. 拿 68eb8c13 和我們重建的 50f0140e，用 `invsqrt_kmb_diff.py` 對齊；
  2. 對照 `invsqrt_fc_g8.py` 的 `st_div1`、`st_div2`、HO 和 `cfg["m"]`，找出對應的參數或程式；
  3. 改完用 `capsweep.sh` 的 emit 量 Toffoli，再用 rebuild 跑完整管線，最後用 `scripts/verify.sh`。
- **時間：** 1～2 天。emit 每次幾分鐘。

### 實驗 3：讓 ThemBones 的後處理工具支援 S/T 相位（mod 8），再對 19ac00a3 跑完整 post-chain
- **期望：** 低。本次在檢查之前的統計已經是 0（affine、pubrw、c3q）或 ≤ 2（hop）。做這件事主要是為了讓實驗 1、2 的 36q 輸出可以用這套工具做精確檢查與化簡。
- **做法：**
  - 在 `invsqrt_pp_sim.py` 加一個 int8 的 mod-8 相位向量，處理角度為 1/8 圈倍數的 Z_POW；
  - 再跑 `invsqrt_pp_pubfull.sh` 和 `invsqrt_fc_s7service.sh`。
- **時間：** 半天。每個 pass 約 10 秒到幾分鐘。

### 實驗 4：squeeze 降到 35q 的完整版，加上更長的重建程式
- **本次已經做了，判死：** 1 個 CCX 的重建要 +238 Toffoli，仍蓋不到 65% 的峰值指令（§3.1）。
- **剩下的變化：**
  - 允許 2～3 個 AND 的重建（`SQ_SMALL` 的 smallfn 已經支援到 6 個支援線）；
  - 或改成「先在 37q 產生器輸出上 squeeze」。
- 這些不會改變數量級，**不建議再投入**。
- 如果實驗 1 做出新的 36q 產生器輸出，可以用同一個指令（約 40 分鐘，單核）快速確認那份輸出有沒有 35q 的空間：
  ```bash
  SQ_P1=1 SQ_P2=1 SQ_SMALL=1 SQ_P1X=1 SQ_EARLY=1 SQ_MAXCCX=45 python -I invsqrt_pp_squeeze.py IN.kmb OUT.kmb 35
  ```

### 實驗 5：在 GB10 GPU 上跑 syed3000 的 LLM 窗口搜尋，對象是 19ac00a3
- **期望：** 很低。q43 上 136 個窗口合計只省 1.0 Toffoli，換到 19ac00a3 估計 < 2 Toffoli/shot（< 0.15%）。
- **需要：**
  - 本機 LLM（vLLM 加上約 27B 的模型）；
  - 把 `window_search/llm_scaleup_fusion_20261116/src`（harvest、facts_run、checker）改成讀 19ac00a3。
- **不建議**，除非其他方向都停了、GPU 又閒著。

## 5. 本次產出的檔案（全部在 scratchpad，沒有改 repo 程式）
- ThemBones 重建：`/tmp/claude-1000/s/074705001606/scratchpad/invsqrt-runs/tb-gen/w1/invsqrt.kmb`（sha 50f0140e…）。日誌：`/tmp/claude-1000/s/074705001606/scratchpad/invsqrt-runs/tb-gen/run1.log`
- 官方驗證：`/tmp/claude-1000/s/074705001606/scratchpad/invsqrt-runs/verify/tb50f/invsqrt.json`（PASS，63,035.528）
- 寬度掃描：`/tmp/claude-1000/s/074705001606/scratchpad/invsqrt-runs/tb-gen/capsweep.sh`、`/tmp/claude-1000/s/074705001606/scratchpad/invsqrt-runs/tb-gen/caps/*/emit.log`
- 後處理工具的結果：`/tmp/claude-1000/s/074705001606/scratchpad/invsqrt-runs/tb-pp/out/`、`/tmp/claude-1000/s/074705001606/scratchpad/invsqrt-runs/tb-pp/svc36/`、`/tmp/claude-1000/s/074705001606/scratchpad/invsqrt-runs/tb-pp/svc37b/`
- 有 numba 的 venv：`/tmp/claude-1000/s/074705001606/scratchpad/invsqrt-runs/venv-numba`
- aarch64 版 kickmix 的「official」目錄：`/tmp/claude-1000/s/074705001606/scratchpad/invsqrt-runs/official`

scratchpad 重開機可能被清掉。要長期保存的話，把 `tb-gen/kit`、`capsweep.sh` 和上面的做法搬進 repo 的 tools（另開票）。
