# 本機分支盤點與整理紀錄

2026-12-17 依工單 WO-007 整理 `verify-quantum-circuit` 的本機分支。
整理時 `main-ai` 在 `5b53498`。只用 `git branch -d` 刪除已完全併入 `main-ai` 的分支，沒有 push，也沒有動遠端分支與 worktree。

## 盤點結果（清理前）

本機共 12 個分支、2 個 worktree。

| 分支 | commit | 是否併入 `main-ai` | upstream | 備註 |
| --- | --- | --- | --- | --- |
| `chore/remove-runner-scripts` | `ddb6315` | 是 | 無 | |
| `exp/wo-000-infra-loop-smoke-test` | `43c71ca` | 是 | 無 | |
| `exp/wo-001-infra-prep-main-ai-and-loop` | `fcfb7c6` | 是 | 無 | |
| `exp/wo-002-infra-vqcc-mcp-worker` | `5af9007` | 是 | 無 | 被 worktree `../verify-quantum-circuit-wo-002` 佔用 |
| `exp/wo-003-infra-mcp-order-targeting` | `660be3e` | 是 | 無 | |
| `feat/vqcc-remove-mcp-worker` | `e66ac88` | 是 | 無 | |
| `main` | `c587069` | 是 | `origin/main` | |
| `main-ai` | `5b53498` | － | `origin/main-ai`（ahead 17） | 整理時的目前分支 |
| `official-baseline` | `22712a2` | 否 | `origin/official-baseline` | |
| `t11-dfthcsos-loader-compiler` | `426eec9` | 否 | `origin/t11-dfthcsos-loader-compiler` | |
| `t71-dqi-860q` | `19b1c17` | 否 | `origin/t71-dqi-860q` | |
| `worktree-wf_31276237-b8b-7` | `c587069` | 是 | 無 | 與 `main` 同一個 commit，沒有對應的 worktree |

Worktree：

| 路徑 | commit | 分支 |
| --- | --- | --- |
| `/home/grason/code/comp/verify-quantum-circuit` | `5b53498` | `main-ai` |
| `/home/grason/code/comp/verify-quantum-circuit-wo-002` | `5af9007` | `exp/wo-002-infra-vqcc-mcp-worker` |

## 已刪除的分支

6 個，全部已完全併入 `main-ai`，`git branch -d` 都成功。需要時可用下面的 commit 重建：`git branch <名稱> <commit>`。

| 分支 | commit |
| --- | --- |
| `chore/remove-runner-scripts` | `ddb6315c1729dc1b0f205a4d11ad348dac45c3b6` |
| `exp/wo-000-infra-loop-smoke-test` | `43c71ca12770ccc6d378d5fa90f918554c3c0861` |
| `exp/wo-001-infra-prep-main-ai-and-loop` | `fcfb7c6ec7701dcc2ef6f65205e487b1becbcc9c` |
| `exp/wo-003-infra-mcp-order-targeting` | `660be3e60255a769fb084cf4f18fa6bd8211fccd` |
| `feat/vqcc-remove-mcp-worker` | `e66ac88a9c8c079a0f33ae01a1143c3b579eb2cf` |
| `worktree-wf_31276237-b8b-7` | `c58706983a96a87115b08e03e944f43430c7c364` |

## 保留的分支與原因

| 分支 | commit | 保留原因 |
| --- | --- | --- |
| `main` | `c587069` | 工單指定保留 |
| `main-ai` | `5b53498` | 工單指定保留 |
| `exp/wo-002-infra-vqcc-mcp-worker` | `5af9007` | 已併入 `main-ai`，但被 worktree 佔用；工單規定不刪分支、不移除 worktree |
| `official-baseline` | `22712a2` | 未併入 `main-ai`，一律不動 |
| `t11-dfthcsos-loader-compiler` | `426eec9` | 未併入 `main-ai`，一律不動 |
| `t71-dqi-860q` | `19b1c17` | 未併入 `main-ai`，一律不動 |
| `exp/wo-007-infra-main-ai-branch-cleanup` | 本檔所在分支 | 本工單的分支，等待審核 |

## 後續建議

以下都需要使用者決定，本次沒有執行。

- `exp/wo-002-infra-vqcc-mcp-worker`：內容已併入 `main-ai`，而且該 worker 之後已被移除（`c7faf81`）。確認 worktree `../verify-quantum-circuit-wo-002` 裡沒有未提交的東西後，可以 `git worktree remove` 再 `git branch -d`。
- `main-ai` 比 `origin/main-ai` 多 17 個 commit 尚未 push。被刪分支的 commit 目前只靠本機 `main-ai` 保存，push 之後才有遠端備份。
- `t11-dfthcsos-loader-compiler`、`t71-dqi-860q`、`official-baseline` 都有遠端對應分支且未併入 `main-ai`，是否併入或封存由使用者決定。
- 本工單分支 `exp/wo-007-infra-main-ai-branch-cleanup` 併回 `main-ai` 後即可用 `git branch -d` 刪除。
