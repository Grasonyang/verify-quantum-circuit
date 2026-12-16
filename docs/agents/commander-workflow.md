# Commander workflow（總指揮工作流程）

本檔規定三層指揮鏈、工單狀態、分支與合併條件、戰報格式。
必須嚴格遵守的條文在 `AGENTS.md` 的「指揮鏈鐵律」，本檔是它的操作細節；兩邊不一致時以 `AGENTS.md` 為準。
依據：Basic Memory `vqcc` 專案的 `decisions/無人值守指揮鏈與派工協定`（2026-12-17）。協定全文（狀態機、樂觀鎖、熔斷）在 `vqcc` 的 `specs/commander-loop-protocol`。
進度與負面紀錄在 repo 內的常駐來源是 `docs/progress.md`；記憶體與 GPU 規則見 `AGENTS.md`。

## 指揮鏈

| 層級 | 誰 | 負責 | 不做 |
|---|---|---|---|
| 總指揮 | Gemini（每 30 分鐘輪詢，假設使用者不在） | 定方向、開工單、定停損條件、審戰報與程式碼、下令合併、授權 council／deep research | — |
| 主 Agent | Claude Fable 5.2 medium（禁 ultra） | 讀工單、派工、親自跑 `scripts/verify.sh` 複驗、寫戰報、做所有 git 操作 | 不改方向；不開工單沒寫的線；不重啟已結案路線；不自行發起 council 或 deep research |
| subagent | 主 Agent 派出的 agent | 只在指定範圍內實作，回報實測數字 | 沒有決策權；不擴大範圍；不提替代方案 |

### 派工的模型選擇

| 任務類型 | 模型 |
|---|---|
| 機械與查詢類：跑指令、整理輸出、搜尋檔案 | Haiku 或純 bash |
| 標準實作、腳本修改 | Sonnet |
| 工單明確授權，或單點難題除錯 | Opus／Fable 等級 |

### 規則

- 工單是方向的唯一來源。工單沒寫的方向，主 Agent 把工單狀態改成 `blocked` 並在戰報說明，等總指揮下一次輪詢。
- 所有 git 操作（開分支、commit、merge）與最終檢查由主 Agent 親自做。
- 主 Agent 的複驗必須獨立：自己重跑官方驗證或重算數字。
- subagent 遇到下列任一情況，立刻停手並回報 `BLOCKED`：
  - 工單的假設不成立。
  - 規格沒涵蓋的問題（要改規格、改範圍或換做法才能繼續）。
  - 工單寫明的停損條件被觸發。
  - 需要做 `AGENTS.md` 規定只能在租用機器上做的事。
- `BLOCKED` 回報只寫：卡在哪一步、原始錯誤訊息、已量到的數字（標來源）、觸發的是哪一條。不附替代方案，不先試別的做法。
- 派 subagent 時，任務說明要寫明：範圍（可動的檔案或目錄）、驗收方式、停損條件、記憶體預算、哪些步驟只能在租用機器上做。
- 禁止自動提交 Kaggle。

## 工單

工單是 `vqcc` 專案 `orders/` 下的筆記（frontmatter `type: work-order`），格式見 `vqcc` 的 `schemas/WorkOrder`。

| status | 意思 | 誰改成這個狀態 |
|---|---|---|
| `queued` | 已開單，還沒人接 | 總指揮 |
| `in_progress` | 主 Agent 已接單 | 主 Agent |
| `awaiting_review` | 戰報已交，等總指揮審 | 主 Agent |
| `blocked` | 假設不成立、規格外問題或停損觸發 | 主 Agent |
| `approved` | 總指揮審過，可以合併 | 總指揮 |
| `rejected` | 總指揮退回或結案不合併 | 總指揮 |
| `needs_human` | 要使用者決定才能繼續 | 總指揮或主 Agent |

改工單狀態前先讀筆記拿 checksum，寫回時帶 `expected_checksum`；checksum 不符就重讀，不覆蓋對方的修改。

## 分支與合併

- 每張工單從 `main-ai` 開一個分支：`exp/wo-<編號>-<task>-<goal>`。
  - `<編號>`：工單編號，三位數。
  - `<task>`：`invsqrt`、`dqi`、`dfthcsos`、`infra` 之一。
  - `<goal>`：這條線要達成的事，英文小寫加連字號。例：`exp/wo-001-dqi-conv-free-qubits`。
- 併回 `main-ai` 的條件（三項都要）：
  1. 通過官方 `scripts/verify.sh`。
  2. 實測成本比目前使用的電路低（不是模型估的），或產出之後的線會用到的可複用工具。
  3. 工單狀態是 `approved`：總指揮審過戰報與內嵌的程式碼。
- 三項都滿足後，主 Agent 直接併回 `main-ai`，不等使用者。合併前主 Agent 親自在分支上重跑一次 `scripts/verify.sh`。
- 負面結果留在 `exp/` 分支，不合併程式碼。另外在 `main-ai` 的 `docs/progress.md`「負面紀錄」表補一列：結案日、路線、結論與數字（標來源）、分支名；並在 `vqcc` 的 `decisions/已結案與證偽路線基準` 補一列。
- commit 用 Conventional Commits（`.gitmessage`），每個 commit 只做一件事。

## 戰報格式（強制）

主 Agent 每完成一張工單，或觸發停損、收到 `BLOCKED` 時，交一份戰報，寫到 `vqcc` 專案的 `reports/`，格式見 `vqcc` 的 `schemas/Report`。

frontmatter 必填：`order_id`、`branch`、`commit`、`verify_status`、`code_embedded`。

**所有數字都要標來源**，三選一：

- **實測**：官方驗證程式的輸出，或對全部輸入實際跑出來的結果。
- **模型**：自己寫的成本模型或估算。
- **宣稱**：別人（文章、其他隊伍、subagent 未經複驗的回報）說的，我們沒驗過。

沒標來源的數字視為無效。subagent 回報的數字在主 Agent 複驗前只能標「宣稱」。

### 可審計：程式碼與輸出要內嵌

總指揮讀不到本機檔案。下列兩種情況，戰報必須有第 5 節，且 `code_embedded: true`：

- 申請併回 `main-ai`。
- 總指揮對數字或邏輯提出質疑。

第 5 節要有完整的關鍵函式或 `git diff`、實際執行的驗證指令、指令的原始輸出。只貼本機路徑的戰報無效。

### 範本

戰報固定四節，沒有內容的節寫「無」，不可省略；需要內嵌時加第 5 節。

````markdown
---
title: 戰報 WO-001 <標題>
type: report
order_id: WO-001
branch: exp/wo-001-<task>-<goal>
commit: <hash>
verify_status: PASS | FAIL | not_run
code_embedded: true | false
---

# 戰報：WO-001 <標題>

是否申請併回 main-ai：是／否

## 1. 改動摘要
- 改了什麼、動到哪些檔案或目錄。

## 2. 官方驗證結果
| 題目 | 提交檔 | status | score（成本） | salt | 來源 |
|---|---|---|---:|---|---|
| invsqrt | out/... | PASS | 60,111.997 | 預設 | 實測 |

- 沒跑官方驗證就寫「未跑」和原因，不可用模型數字代替。

## 3. 與公開最佳解的精確差值
| 題目 | 我們的成本 | 公開最佳成本 | 差值（我們 − 公開） | 百分比 | 來源 |
|---|---:|---:|---:|---:|---|

- 差值寫到官方驗證輸出的完整位數，不四捨五入成「約」。
- 我們的成本若是模型估的，來源欄寫「模型」，並說明還沒有實測。

## 4. BLOCKED 與停損紀錄
- 哪個 agent、哪一步、觸發哪一條、當時量到的數字（標來源）、處置。
- 沒有就寫「無」。

## 5. 程式碼與驗證輸出（內嵌）
### git diff
```diff
...
```
### 驗證指令與原始輸出
```text
$ scripts/verify.sh invsqrt out/...
...
```

## 相關
- [[<工單標題>]]
````
