# Issue tracker：Local Markdown

本 repo 的 issue 與 spec 以 markdown 檔記在 `.scratch/`。之後接上 GitHub 或 Linear 時，改寫本檔即可。

## 慣例

- 一個 feature 一個目錄：`.scratch/<feature-slug>/`
- spec 是 `.scratch/<feature-slug>/spec.md`
- 實作 issue 一張一檔：`.scratch/<feature-slug>/issues/<NN>-<slug>.md`，從 `01` 編號，不合併成單一檔
- 狀態記在 issue 檔開頭附近的 `Status:` 行
- 討論與歷史附在檔尾的 `## Comments` 標題下

## skill 說「發布到 issue tracker」時

在 `.scratch/<feature-slug>/` 下新增檔案（目錄不存在就建立）。

## skill 說「讀取相關 ticket」時

讀所指路徑的檔案。使用者通常會直接給路徑或 issue 編號。

## Wayfinding（`/wayfinder` 使用）

- **Map**：`.scratch/<effort>/map.md`（Notes / Decisions-so-far / Fog）。
- **Child ticket**：`.scratch/<effort>/issues/NN-<slug>.md`，從 `01` 編號；`Type:` 行記類型（`research`/`prototype`/`grilling`/`task`），`Status:` 行記 `claimed`/`resolved`。
- **Blocking**：開頭附近的 `Blocked by: NN, NN`；列出的檔案都 `resolved` 才算解除。
- **Frontier**：掃 `.scratch/<effort>/issues/` 找開放、未被阻擋、未被認領的檔案，編號最小者優先。
- **Claim**：開工前先設 `Status: claimed` 並存檔。
- **Resolve**：答案寫在 `## Answer` 標題下，設 `Status: resolved`，再把一行摘要加連結附到 `map.md` 的 Decisions-so-far。
