# verify-quantum-circuit

Kaggle 競賽 [Google Verifiable Quantum Circuit Compilation](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation) 的工作目錄。
三題（invsqrt、dqi、dfthcsos）各交一份 kickmix 電路，官方驗證程式算出每題的成本（越低越好），總分是三題「參考成本 ÷ 成本」的幾何平均（越高越好）。

**先讀 [`docs/progress.md`](docs/progress.md)**：白話的進度總覽，包括目前成績、試過什麼、為什麼失敗、下一步。

## 目錄

| 路徑 | 內容 |
|---|---|
| `src/q1_invsqrt/` `src/q2_dqi/` `src/q3_dfthcsos/` | 每題自己寫的程式，編號依官方的 Benchmark I、II、III |
| `scripts/verify.sh` | 用官方驗證程式驗一份提交 |
| `scripts/baseline.sh` | 驗官方範例提交，結果在 `results/baseline/` |
| `scripts/experiment.py` | 實驗工具：快檢 → 多 salt 官方驗證 → 記錄 → 更新最佳 |
| `scripts/smoke.py` | 快速檢查（metric 格式檢查 + 各題快檢），幾秒 |
| `scripts/dqi_queue.sh` | dqi 佇列：同一時間只跑一個會載入 dqi 電路的工作 |
| `tools/invsqrt_profile.py` | invsqrt 電路剖面：逐指令 live-qubit 數、各階段 Toffoli、rotation 權重位元 |
| `tools/invsqrt_anchor_align.py` | 兩份 invsqrt 電路的 Toffoli 差額落在哪一段：用共有乘積當錨點對齊 |
| `tools/kmb_stream.py` | 串流讀 .kmb（不整個載入），也能切成小段 .kmb |
| `tools/dqi_kmb_profile.py` | dqi 電路靜態剖面：指令數、條件 Toffoli、時間軸、qubit live 區間（1 GB 電路 13 秒、< 1 GiB） |
| `tools/dqi_replay.py` | 分段重播官方 dqi 驗證（≤ 4 GiB）：結果與官方相同，另外列出失敗 shot 的輸入；可餵自訂輸入 |
| `tools/dqi_structure_report.py` | 把剖面與重播結果整理成各階段 Toffoli、live qubit、失敗 shot 的表 |
| `tools/dqi_make_shots.py` | 造 dqi 自訂輸入（指定 weight、官方分佈、或從 JSON 讀失敗 shot 的錯誤），給 `dqi_replay.py --shots-npz` |
| `tools/dqi_probe.py` | 定位失敗 shot 從哪個指令開始出錯：HMR 前的值、線性關係違反、罕見的非 0 qubit |
| `tools/dqi_bfix_shots.py` | 造 B 類失敗分析用的輸入：同 weight 隨機、同位置換值的「家族」、失敗輸入的變體、分類用批次（#69） |
| `tools/dqi_bfix_census.py` | 大量隨機抽樣找 B 類失敗（平行跑 `dqi_replay.py`，GB10 上每秒約 2,800 發），量失敗率 |
| `tools/dqi_bfix_state.py` | 看解碼器中途狀態：各暫存器只跟位置有關／隨值變動／全 0、Λ 係數是否已算出、失敗輸入多出來的全 0 暫存器 |
| `tools/dqi_bfix_skipmid.py` | 「跳過中段」實驗：正向跑到乾淨切點後直接接反向段，判斷失敗出在哪一大段 |
| `tools/kmb_edit.py` | 串流改寫 .kmb：一段指令解開成一列一個指令，插入／修改後寫回 |
| `tools/kmx_stream.py` `tools/dqi_kmx_diff.py` | 讀上游釋出的 .kmx 階段，與 .kmb 的一段指令比對 |
| `tools/invsqrt_rotation_fit.py` | invsqrt rotation 區塊：探測全部 x 的 rotation bit 與誤差、用線性規劃重新擬合角度（讓 min_margin 最大）、改寫電路 |
| `tools/invsqrt_angle_fit.py` | invsqrt rotation 角度重調：記下各 x 的 rotation 位元，用線性規劃讓最小餘裕最大 |
| `tools/invsqrt_toffoli_scan.py` | 找恆為 0／1 或等於 XOR 的多餘 Toffoli |
| `tools/invsqrt_qubit_roles.py` | 在指定指令猜每個 qubit 存的是 x、k、m、s、r、y 的哪個 bit |
| `tools/invsqrt_span_trace.py` | invsqrt 的 affine span 追蹤：哪些 bit（s、r、帶號餘數 c1、m、k）能由 qubit 的 XOR 取出、何時出現或消失；`verify` 對全部 x 窮舉確認 |
| `tools/invsqrt_mirror_compare.py` | invsqrt 正向與反算的比較：`rounds` 用延後相位修正的 HMR 位元把除法一輪一輪對起來、列每輪 Toffoli；`span` 比較兩個指令點的狀態，`--verify` 對全部 x 窮舉確認 |
| `tools/invsqrt_product_match.py` | 兩份 invsqrt 電路是不是同一份改出來的：比每個 Toffoli 乘積（x 的函數）的指紋，不受 qubit 編號與順序影響；列共有比例與對應位置（#55） |
| `tools/invsqrt_kmb_diff.py` | 兩份 invsqrt 電路逐段比對：difflib 對齊指令（量測位元編號不算），配 `invsqrt_profile.py --csv` 列出每塊不同處的 Toffoli 差，`--show` 印指令 |
| `tools/invsqrt_lsb_drop.py` | 把 Entangled 39q「除法每列拿掉除數最低位 s3」的改寫套到別的電路（只改正向）；在 19ac00a3 上精度不夠，留作可重現的反例（#39） |
| `tools/dfthcsos/` | dfthcsos 提交的 pipeline（`build.py` 一條指令產生提交）與成本計算機 `costs.py`，見該資料夾的 README |
| `tools/invsqrt_plan1_model.py` | invsqrt 新架構（短開根號 + 多項式）的位元精確定點模型：全部 x 的誤差／tol、min_margin，搜尋最小位寬 |
| `tools/invsqrt_block_bench.py` | kickmix 區塊實測：加減（依 ancilla 數）、非回復除法一輪、開根號、截斷平方／乘法、雙射步 |
| `tools/invsqrt_plan_cost.py` | 把定點模型與區塊實測組成 Q、Toffoli、rotation、cost，並和 19ac00a3 的階段成本校準 |
| `tools/invsqrt_familyc_model.py` | invsqrt family C（19ac00a3）的位元精確模型：除數寬度 w 的位寬、誤差、ΔC、峰值 qubit 估計；`probe` 對全部 x 讀暫存器、和 e、u、y 比對 |
| `tools/invsqrt_overflow_q.py` | invsqrt 相位誤差的溢位項 q（#48）：在全部 x 上驗證 `Vc − V* = q·2^k + (r_cur − r*)`、找載入 bit 的來源線、q 要看幾條線（條件熵）、假設 q 免費時 LP 重擬的 rotation 成本上限 |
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

## 實驗

```bash
.venv/bin/python scripts/experiment.py run invsqrt --label 新加法器 --submission out/invsqrt.kmb
.venv/bin/python scripts/experiment.py run invsqrt --label v2 --gen "python src/q1_invsqrt/build.py {out}"
.venv/bin/python scripts/experiment.py best          # 各題目前最佳
.venv/bin/python scripts/experiment.py log invsqrt   # 最近的實驗
```

1. 有 `--gen` 就先跑產生器，`{out}` 換成這次實驗的輸出路徑。
2. 快檢（`scripts/smoke.py`）：Kaggle metric 的格式檢查（指令白名單、id 上限、register 數、npz 規格），
   加上 invsqrt 抽樣模擬、dfthcsos 1 shot/address。幾秒內擋掉壞掉的電路。
3. 官方驗證跑 3 個固定的 salt（`--n-salts`、`--salts` 可改），記下每個 salt 的成本與平均。
4. 每次實驗加一行到 `results/experiments/<題目>/ledger.jsonl`；所有 salt 都 PASS 且平均成本比目前最佳低，
   就更新 `best.json` 並把提交複製到 `best/`。

「變好」看多個 salt 的平均成本：public 與 private 排行榜用不同的秘密 salt（issue #5）。

## 記憶體

gx10 的 CPU 與 GPU 共用記憶體，用光就要硬重開，規則見 `AGENTS.md`。
dqi 的電路不要在 Jupyter kernel 裡載入，一律用 `scripts/verify.sh dqi` 跑。
要分析電路內部時用 `tools/dqi_kmb_profile.py` 與 `tools/dqi_replay.py`：它們一段一段讀，不整個載入（RSS 約 1–2.3 GB）。
`verify.sh dqi` 與 `smoke.py dqi` 會自動經過 `scripts/dqi_queue.sh` 排隊（`~/.cache/vqcc/dqi.lock`），
一次只跑一個，並等到可用記憶體至少 16 GB 才開始。
`scripts/verify.sh` 的第一個參數是官方的題目名稱（`invsqrt`、`dqi`、`dfthcsos`），不是 `src/` 下的資料夾名稱。
