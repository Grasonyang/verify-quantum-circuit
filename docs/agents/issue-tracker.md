# Issue tracker：GitHub Issues + Project

本 repo（私有）的票開在 GitHub Issues：`Grasonyang/verify-quantum-circuit`，透過 GitHub Project「VQCC 競賽開發」（https://github.com/users/Grasonyang/projects/12）檢視。用 `gh` 操作。

## 票的種類

| 標籤 | 用途 | 內容 |
|---|---|---|
| `type:feature` | tracer-bullet 垂直切片，做完可獨立驗證 | What to build、Acceptance criteria、Blocked by |
| `type:experiment` | 優化假設 | 假設、預期收益（Δscore）、驗收方式、結果；失敗以 not planned 關閉，留下負面紀錄 |
| `type:research` | 只讀研究 | 問題、答案（寫在 issue 的 comment 或內文 `## Answer`） |

另有 `task:invsqrt`、`task:dqi`、`task:dfthcsos`、`task:infra` 標明題目，`ready-for-agent` 表示可直接接手，`needs-x86`、`needs-user` 表示卡在外部條件。

Project 欄位：Status（Todo / In Progress / Done）、Task、票種、Δscore（合併後對總分的實測貢獻）。

## 慣例

- 拆票照 mattpocock `to-tickets` 的流程：垂直切片、每張票一個全新 context 做得完、Blocked by 只寫真正的前置條件。阻擋關係用 GitHub 原生的 blocked-by 連結；Project 的 Parent issue 與 Sub-issues progress 欄位可用。
- 票裡不寫檔案路徑或程式碼片段（容易過時），除非是決定本身。
- 一張票一個 PR，base 是 `main-ai`，PR 描述寫官方驗證的分數與 salt。`main-ai` 的合併要總指揮審核通過（見 `docs/agents/commander-workflow.md`）；使用者再從 `main-ai` cherry-pick 到 `main`。
- `main-ai` 不是預設分支，PR 內文的 `Closes #N` 不會自動關票：合併後手動 `gh issue close N --comment ...`。
- 每個 commit 只做一件事，方便單獨 cherry-pick。

## skill 說「發布到 issue tracker」時

`gh issue create -R Grasonyang/verify-quantum-circuit`，加上述標籤，再 `gh project item-add 12 --owner Grasonyang --url <issue url>` 並設定 Task、票種欄位。依阻擋順序先開被依賴的票，才能引用真實編號。

## skill 說「讀取相關 ticket」時

`gh issue view <編號> -R Grasonyang/verify-quantum-circuit --comments`。
