# verify-quantum-circuit

Kaggle 競賽 [Google Verifiable Quantum Circuit Compilation](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation) 的工作目錄。
三題（invsqrt、dqi、dfthcsos）各交一份 kickmix 電路，官方驗證程式算出 score，越低越好。

## 目錄

| 路徑 | 內容 |
|---|---|
| `src/q1_invsqrt/` `src/q2_dqi/` `src/q3_dfthcsos/` | 每題自己寫的程式，編號依官方的 Benchmark I、II、III |
| `scripts/verify.sh` | 用官方驗證程式驗一份提交 |
| `scripts/baseline.sh` | 驗官方範例提交，結果在 `results/baseline/` |
| `out/` | 產生的電路與驗證結果（不進 git） |
| `results/` | 實驗輸出與舊資料（不進 git） |
| `~/.datasets/google-vqcc/data/` | 比賽資料：官方驗證程式、範例提交、題目 PDF |

## 開始寫

1. VS Code 連上 gx10 後，裝 Python 與 Jupyter 兩個擴充套件（裝在遠端）。
2. 右下角的直譯器選 `.venv`。
3. 打開 `src/q1_invsqrt/explore.py`，游標放進任一個 `# %%` 格子按 Shift+Enter。

套件用 uv 管理：`uv add <套件>` 新增，`uv sync` 依 `uv.lock` 重建 `.venv`。

## 驗證

```bash
scripts/verify.sh invsqrt out/invsqrt.kmb
```

不給提交檔就驗官方範例。官方範例的基準：

| 題目 | score | 時間 | 記憶體 |
|---|---|---|---|
| invsqrt | 2.08e6 | 1 分 40 秒 | 0.5 GB |
| dqi | 2.44e13 | 3 分 45 秒 | 9.3 GB |
| dfthcsos | 3.36e9 | 33 秒 | 1.1 GB |

## 記憶體

gx10 的 CPU 與 GPU 共用記憶體，用光就要硬重開，規則見 `AGENTS.md`。
dqi 的電路不要在 Jupyter kernel 裡載入，一律用 `scripts/verify.sh dqi` 跑，一次一個。
`scripts/verify.sh` 的第一個參數是官方的題目名稱（`invsqrt`、`dqi`、`dfthcsos`），不是 `src/` 下的資料夾名稱。
