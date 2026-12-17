# Commander workflow（指揮工作流程）

本檔規定指揮鏈、工單狀態、分支與合併條件、戰報格式。
必須嚴格遵守的條文在 `AGENTS.md` 的「指揮鏈鐵律」，本檔是它的操作細節；兩邊不一致時以 `AGENTS.md` 為準。
依據：Basic Memory `vqcc` 專案的 `decisions/使用者在線指揮與 gx10-mcp 派工協定`（2026-12-17）。協定全文（狀態機、樂觀鎖、熔斷）在 `vqcc` 的 `specs/commander-loop-protocol`。
進度與負面紀錄在 repo 內的常駐來源是 `docs/progress.md`；記憶體與 GPU 規則見 `AGENTS.md`。

## 指揮鏈

| 層級 | 誰 | 負責 | 不做 |
|---|---|---|---|
| 指揮 | 使用者（預設在線；`/loop` 時不在） | 定方向、定停損條件、決定合併與否、授權 council／deep research | — |
| 主 Agent | 首腦 AI：Gemini、雲端 Claude 或其他支援 MCP 的 AI，透過 gx10-mcp 操作 | 開工單、用 `runner_dispatch` 派工、看 job 狀態、審戰報與分支 diff、轉達使用者的決定 | 不替使用者核准合併；不推翻已結案路線 |
| 執行 Agent | 被 gx10-mcp 派工的 CLI（claude、codex、agy 等），或使用者直接開的互動 session；用 Claude 時是 Fable 5.2 medium（禁 ultra） | 讀工單、派 subagent、親自跑 `scripts/verify.sh` 複驗、寫戰報、做所有 git 操作 | 不改方向；不開工單沒寫的線；不重啟已結案路線；不自行發起 council 或 deep research |
| subagent | 執行 Agent 派出的 agent | 只在指定範圍內實作，回報實測數字 | 沒有決策權；不擴大範圍；不提替代方案 |

### `/loop`：無人值守

- 預設是使用者在線指揮。使用者對首腦 AI 輸入「/loop」（或「/loop <專案>」）才代表使用者不在螢幕前面（2026-12-18）。
- 這段期間首腦 AI 自行派工、追蹤 job、審戰報與分支 diff、把結論寫回工單與戰報，不停下來等回覆。
- 紅線不變：不改方向、不重啟已結案路線、不核准合併、不 push、不提交 Kaggle。審完的工單停在 `awaiting_review`，等使用者回來決定。
- 同一張工單連續失敗兩次就停手並記錄原因。

### 派工方式

- 派工走 gx10-mcp 的 ai-runner，本 repo 在登記表裡的專案名稱是 `vqcc`。
- 首腦 AI 開好工單（或把工單改成 `approved`）後，呼叫 `runner_dispatch(project="vqcc", ref="WO-NNN")`。
- ai-runner 在啟動前檢查工單是否待辦，連續失敗兩次就不再接受同一張；這些檢查是 ai-runner 的 hook，不在本 repo。
- 同一專案一次只跑一張工單；不同專案互不阻擋。
- 用 `runner_get_job`、`runner_list_jobs` 看進度，用 `runner_get_branch_diff(project="vqcc", branch=...)` 看分支對 `main-ai` 的 diff。

### 派工的模型選擇

| 任務類型 | 模型 |
|---|---|
| 機械與查詢類：跑指令、整理輸出、搜尋檔案 | Haiku 或純 bash |
| 標準實作、腳本修改 | Sonnet |
| 工單明確授權，或單點難題除錯 | Opus／Fable 等級 |

### 規則

- 方向來自使用者：工單，或使用者在互動 session 的直接指示。工單沒寫的方向，執行 Agent 把工單狀態改成 `blocked` 並在戰報說明，等使用者或首腦 AI 處理。
- 所有 git 操作（開分支、commit、merge）與最終檢查由執行 Agent 親自做。
- 執行 Agent 的複驗必須獨立：自己重跑官方驗證或重算數字。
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
| `queued` | 已開單，還沒人接 | 首腦 AI |
| `in_progress` | 執行 Agent 已接單 | 執行 Agent |
| `awaiting_review` | 戰報已交，等審查 | 執行 Agent |
| `blocked` | 假設不成立、規格外問題或停損觸發 | 執行 Agent |
| `approved` | 審過且使用者同意，可以合併 | 首腦 AI（經使用者同意） |
| `rejected` | 退回或結案不合併 | 首腦 AI 或使用者 |
| `needs_human` | 要使用者決定才能繼續 | 首腦 AI 或執行 Agent |

改工單狀態前先讀筆記拿 checksum，寫回時帶 `expected_checksum`；checksum 不符就重讀，不覆蓋對方的修改。

## 分支與合併

- 每張工單從 `main-ai` 開一個分支：`exp/wo-<編號>-<task>-<goal>`。
  - `<編號>`：工單編號，三位數。
  - `<task>`：`invsqrt`、`dqi`、`dfthcsos`、`infra` 之一。
  - `<goal>`：這條線要達成的事，英文小寫加連字號。例：`exp/wo-001-dqi-conv-free-qubits`。
- 併回 `main-ai` 的條件（三項都要）：
  1. 通過官方 `scripts/verify.sh`。
  2. 實測成本比目前使用的電路低（不是模型估的），或產出之後的線會用到的可複用工具。
  3. 使用者同意合併：直接指示，或工單狀態是 `approved`（首腦 AI 審過戰報與程式碼，並取得使用者同意）。
- 三項都滿足後，執行 Agent 直接併回 `main-ai`。合併前執行 Agent 親自在分支上重跑一次 `scripts/verify.sh`。
- 負面結果留在 `exp/` 分支，不合併程式碼。另外在 `main-ai` 的 `docs/progress.md`「負面紀錄」表補一列：結案日、路線、結論與數字（標來源）、分支名；並在 `vqcc` 的 `decisions/已結案與證偽路線基準` 補一列。
- commit 用 Conventional Commits（`.gitmessage`），每個 commit 只做一件事。

## 戰報格式（強制）

執行 Agent 每完成一張工單，或觸發停損、收到 `BLOCKED` 時，交一份戰報，寫到 `vqcc` 專案的 `reports/`，格式見 `vqcc` 的 `schemas/Report`。

frontmatter 必填：`order_id`、`branch`、`commit`、`verify_status`、`code_embedded`。

**所有數字都要標來源**，三選一：

- **實測**：官方驗證程式的輸出，或對全部輸入實際跑出來的結果。
- **模型**：自己寫的成本模型或估算。
- **宣稱**：別人（文章、其他隊伍、subagent 未經複驗的回報）說的，我們沒驗過。

沒標來源的數字視為無效。subagent 回報的數字在執行 Agent 複驗前只能標「宣稱」。

### 可審計：程式碼與輸出要內嵌

首腦 AI 讀不到本機檔案。下列兩種情況，戰報必須有第 5 節，且 `code_embedded: true`：

- 申請併回 `main-ai`。
- 使用者或首腦 AI 對數字或邏輯提出質疑。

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
