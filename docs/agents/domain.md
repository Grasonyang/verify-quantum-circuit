# Domain Docs

工程 skills 探索本 repo 前，依下列規則讀取領域文件。本 repo 是 single-context。

## 探索前先讀

- 根目錄 **`GLOSSARY.md`**：唯一的專案名詞來源。
- **`docs/adr/`**：讀與本次工作區域相關的 ADR；索引見 `docs/adr/README.md`。

尚未定案的名詞或決策，直接繼續工作，不要預先建立；`/domain-modeling` 會在名詞或決策真正定案時寫入。

## 檔案結構

```
/
├── GLOSSARY.md
├── docs/adr/
│   ├── README.md
│   └── 0001-<slug>.md
└── src/
```

## 使用詞彙表的用語

產出中提到領域概念（issue 標題、重構提案、假設、測試名稱）時，用 `GLOSSARY.md` 定義的名詞，不用它列在 _Avoid_ 的同義詞。
需要的概念不在詞彙表裡，代表要嘛是在發明專案不用的語言（重新考慮），要嘛是真的缺口（記下來交給 `/domain-modeling`）。

## 標出與 ADR 的衝突

產出與既有 ADR 牴觸時，明白寫出來，不要默默覆蓋：

> _與 ADR-0003 牴觸，但值得重開，因為……_
