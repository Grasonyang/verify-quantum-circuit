# AGENTS.md

本檔只記錄 `verify-quantum-circuit` 的長期開發規則；名詞以 `GLOSSARY.md` 為準。

## Dev notes（開發注意事項）

- GPU 叢集（k3d + HAMi）的建立方式與踩雷：[GPU 叢集](docs/dev/gpu-cluster.md)

## Agent skills

### Issue tracker

Issue 與 PR 開在 GitHub（私有 repo），透過 GitHub Project 檢視；AI 開發在 `main-ai` 分支。見 `docs/agents/issue-tracker.md`。

### Domain docs

Single-context：根目錄 `GLOSSARY.md` 加 `docs/adr/`。見 `docs/agents/domain.md`。

### Commander workflow

指揮鏈（總指揮 → 主 Agent → 子 Agent）、每日 `exp/` branch 與合併條件、戰報格式。
子 Agent 遇規格外問題或停損條件回報 `BLOCKED`。見 `docs/agents/commander-workflow.md`。

## 本機 GB10 安全規則

gx10 是 GB10，CPU 與 GPU 共用同一塊記憶體：GPU 記憶體用光就等於整台機器記憶體用光，驅動會死鎖、只能硬重開。

- 會把 GPU 記憶體推到上限的工作（超額配置、「配置到失敗為止」、故意製造 OOM、HAMi 限額超限測試）只在租用機器上跑。
- 在 GB10 上只做有界的小量配置（單次總配置 ≤ 4 GiB，先用 `free -g` 確認可用記憶體）。
  - 唯一例外（使用者 2026-12-09 同意）：比賽 dqi 題的官方驗證程式會把整個電路載入主程序，約需 9.3 GB，本機可放寬到 12 GB。限 `--max-workers 1`、一次只跑一個、跑之前先 `free -g`；其他工作仍是 4 GiB。
- 派 agent 時，任務說明寫明哪些步驟只能在租用機器上做。

## Commits

用 Conventional Commits，格式見 `.gitmessage`（已設為本 repo 的 `commit.template`）。
