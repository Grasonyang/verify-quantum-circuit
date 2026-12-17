# AGENTS.md

本檔只記錄 `verify-quantum-circuit` 的長期開發規則；名詞以 `GLOSSARY.md` 為準。
指揮鏈與資源規則的依據是 Basic Memory `vqcc` 專案的 `decisions/使用者在線指揮與 gx10-mcp 派工協定`（2026-12-17，取代同日稍早的 `decisions/無人值守指揮鏈與派工協定`）；本檔與該決策不一致時，回報使用者，不自行解讀。

## Dev notes（開發注意事項）

- GPU 叢集（k3d + HAMi）的建立方式與踩雷：[GPU 叢集](docs/dev/gpu-cluster.md)

## Agent skills

### Issue tracker

Issue 與 PR 開在 GitHub（私有 repo），透過 GitHub Project 檢視；AI 開發在 `main-ai` 分支。見 `docs/agents/issue-tracker.md`。

### Domain docs

Single-context：根目錄 `GLOSSARY.md` 加 `docs/adr/`。見 `docs/agents/domain.md`。

### Commander workflow

指揮鏈、工單狀態、戰報格式、分支與合併的細節見 `docs/agents/commander-workflow.md`。下面「指揮鏈鐵律」是必須嚴格遵守的條文。

## 指揮鏈鐵律

### 1. 指揮鏈與模型派工

- **指揮是使用者**，預設在線指揮，不假設使用者不在。方向、停損條件、合併與否都由使用者決定。
- **`/loop` 時為無人值守**（2026-12-18）：使用者對首腦 AI 輸入「/loop」（或「/loop <專案>」）才代表使用者不在。這段期間首腦 AI 自行派工、追蹤、審戰報與 diff、把結論寫回工單，不停下來等回覆；但不改方向、不重啟已結案路線、不核准合併（審完停在 `awaiting_review` 等使用者回來）、不 push、不提交 Kaggle，同一張工單連續失敗兩次就停手並記錄原因。
- **主 Agent 是首腦 AI**（Gemini、雲端 Claude 或其他支援 MCP 的 AI），透過 gx10-mcp 操作：讀寫 Basic Memory、開工單、用 `runner_dispatch` 派工、看 job 狀態與分支 diff、審戰報。首腦 AI 轉達使用者的決定，不替使用者核准合併。
- **執行 Agent 是被派工的 CLI**（claude、codex、agy 等，由 gx10-mcp 的 ai-runner 在本 repo 目錄啟動），或使用者直接開的互動 session。用 Claude 時是 Fable 5.2 medium，禁止開 ultra 或過度思考模式。執行 Agent 只做三件事：
  1. 讀工單，把它拆成原子任務派給 subagent。
  2. 親自跑 `scripts/verify.sh` 獨立複驗，不沿用 subagent 回報的數字。
  3. 寫戰報。
- 執行 Agent 不改方向、不開工單沒寫的新線、不重啟已結案路線（`docs/progress.md` 的「負面紀錄」與 `vqcc` 的 `decisions/已結案與證偽路線基準`）。
- **subagent 模型依任務複雜度選**：
  - 機械與查詢類（跑指令、整理輸出、搜尋檔案）：Haiku 或純 bash。
  - 標準實作與腳本修改：Sonnet。
  - Opus／Fable 等級：只有工單或使用者明確授權，或卡在單點難題需要除錯時才用。
- **subagent 沒有決策權**。遇到下列任一情況，立刻停手回報 `BLOCKED`，附原始錯誤訊息與已量到的數字：
  - 工單的假設不成立。
  - 規格沒涵蓋的問題。
  - 停損條件被觸發。
- `BLOCKED` 回報不附替代方案，subagent 也不先試別的做法。

### 2. Council 與 deep research 禁令

- 執行 Agent 與 subagent 預設不得自行發起 council 或 deep research。
- 兩者都要使用者同意（直接說，或由首腦 AI 寫進工單）。
- 獲授權的 council 每次只審一個核心問題，結論必須附可以實算驗證的數字。

### 3. 分支與合併

- 分支以工單任務命名：`exp/wo-<編號>-<task>-<goal>`（例：`exp/wo-001-dqi-conv-free-qubits`）。不再用日期切分支。
- 併回 `main-ai` 要同時滿足：
  1. 通過官方 `scripts/verify.sh`。
  2. 實測成本比目前使用的電路低，或產出之後會用到的可複用工具。
  3. 使用者同意合併：直接指示，或首腦 AI 審過戰報與程式碼後，經使用者同意把工單改成 `approved`。
- 條件都滿足後，執行 Agent 直接併回 `main-ai`。
- 沒有使用者明確指示不 `git push`。

### 4. 可審計鐵律

首腦 AI 讀不到本機檔案，只能透過 gx10-mcp 讀 Basic Memory 與分支 diff。下列兩種情況，執行 Agent 必須把內容直接寫進 `vqcc` 專案的戰報筆記（`reports/`）：

- 申請併回 `main-ai` 的改動。
- 使用者或首腦 AI 對實驗數字或邏輯提出質疑時。

要寫進去的內容：

- 完整的關鍵函式或 `git diff`。
- 實際執行的驗證指令。
- 驗證指令的原始輸出。

只貼本機路徑的戰報無效。

### 5. Kaggle

- 禁止自動提交 Kaggle。上傳只在使用者明確指示時做。

### 6. 本 repo 不放派工相關的東西

- 派工、佇列、執行引擎、啟動前後的檢查（hook）都屬於 gx10-mcp 的 ai-runner（獨立 repo `gx10-ai-runner`），設定在 `~/services/gx10-ai-runner/`。
- 本 repo 不放 worker、輪詢或派工腳本、hook，也不在 repo 目錄寫入 runner 的 log 或狀態。
- 本 repo 只保留規則文件（本檔與 `docs/agents/`）與競賽本身的程式。

## 本機記憶體與 GPU 規則

gx10 是 DGX Spark（GB10），CPU 與 GPU 共用同一塊 121 GiB 記憶體：GPU 記憶體用光就等於整台機器記憶體用光，驅動會死鎖、只能硬重開，Basic Memory 等常駐服務也會跟著倒。

- 先前的 4 GiB／12 GB 上限已解除（2026-12-17）。
- 適合的題目可以用 GPU 加速（例：`dfthcsos` 的訓練與量化）。
- 跑重負載或平行任務前先跑 `free -g`，算好這批工作的總用量，確認跑起來之後 `available` 還剩至少 30 GiB；任何時候不得低於 20 GiB。
- 不做沒有上限的配置：「配置到失敗為止」、故意製造 OOM、HAMi 限額超限測試只在租用機器上跑。
- dqi 官方驗證約需 9.3 GB，維持 `--max-workers 1` 並經 `scripts/dqi_queue.sh` 排隊（`scripts/verify.sh dqi` 會自動處理）。
- 派 agent 時，任務說明寫明記憶體預算，以及哪些步驟只能在租用機器上做。

## Commits

用 Conventional Commits，格式見 `.gitmessage`（已設為本 repo 的 `commit.template`）。
