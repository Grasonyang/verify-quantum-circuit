# NOTES：kickmix 積木成本（支線，2026-12-16）

給下一個接手的人：這條線只做「量」，沒有改任何提交電路。結果的白話說明在同目錄 `README.md`。

## 做了什麼

- `bench_blocks.py`：對 kickmix `CircuitBuilder` 的積木（加減、比較、零測試、多控制 X、AND、查表、unary iteration、GF 乘法／反元素／除法／相位打入／乘常數、受控旋轉）在多個大小建小電路，256 個隨機輸入模擬，檢查值正確、借用 qubit 歸零、相位沒翻。99 列全過。輸出 `out/kickmix_blocks/blocks.json`、`blocks.md`。
- `build_refs.py`：建三份官方參考電路成 .kmx（`out/kickmix_blocks/refs/`）。dqi 參考電路建起來只要 7.5 秒、1.7 GB，.kmx 1.5 GB。
- `marks.py`：照 `builder.mark` 的 @enter/@exit 標記逐行分段統計 Toffoli（dqi 1.5 GB 檔 18 秒）。
- 官方驗證 invsqrt 參考電路：PASS，成本 2,076,774.23（Q 260、Toffoli 7,735、37 旋轉、誤差只用 0.477），結果在 `out/kickmix_blocks/verify/invsqrt.json`。

## 量到的數字（實測）

- 量子＋量子加法 n 位元：n−1 Toffoli 但借 n−2 qubit；用 `set_max_qubits` 限制只借 e 個時是 2n−3−e（9 位元：e=0→15、3→12、7→8）。公開 invsqrt 9 位元列是 8，只用約 3 條進位線 → 在 invsqrt 的 qubit 預算下 kickmix 貴約 50%。
- 受控加法 2n+3；invsqrt 參考的 AND 列寫法 2n−1。
- 零測試：`flip_if_equal(a,0)` 是 n；X 包 `multi_controlled_x` 是 n−1（12 位元 11，和公開 dqi 掃描一樣），借 n−2。
- GF(2^12) 乘法 63（受控 75），公開 42。反元素 315（借 60；scaffold 版借 48、清掉免費）。除法 378。
- `gf2_phase_by_product`、`gf2_imul` 常數：0 Toffoli。
- 查表：`init_lookup` 一律 2^a−2（表要補滿，補的列也付錢）；`unary_iteration(addr, range(L))` 約 L；`del_lookup` 只多 2、7、18、41（a=3,5,7,9）。化學 1,219 列：每電路 1,224 vs 公開約 215。
- 所有積木的條件修補都只有 CZ/Z，所以每 shot Toffoli = 靜態數。
- 怪現象：`multi_controlled_x` 不理 `set_max_qubits`（上限 13 用到 23）；`flip_if_equal` 上限不夠就報錯。

參考電路拆解（實測）：
- invsqrt：正向 3,874（Horner 1,071、乘 M 1,043、乘 y0 867、平方 442、反規格化 300、規格化 120）＋反算 3,861。積木別：進位 55%、部分乘積 AND 34%、受控 SWAP 11%。比值 34.55 = qubit 7.22 × Toffoli 當量 4.78。
- dqi：5,725,461 = EEA 乘加掃描 50%、Forney（每位置反元素 315 + 36）25%、搬移 8%、swap 7%、商 6%。GF 乘法共 64%。比值 80 = Toffoli 18.1 × qubit² 4.42。
- 化學：比值 13.75 = lambda 1.05 × Toffoli 7.25 × qubit 1.80；查表每趟 39,740 vs 3,220（12.3 倍）。

## 沒做／失敗

- 沒有量「公開電路的加法怎麼只用 3 條線做到 n−1」，只引用舊報告的數字。
- dqi 的公開對照數（42、11、chain 55.6k 等）是舊報告的數字，這次沒重量。
- 沒有比較 kickmix 加法在 btol（近似）模式下的成本。

## 下一步（確切）

1. 若主線（invsqrt 自製產生器）想用 kickmix 積木：加法一定要自己寫（kickmix 只借 3 條線時是 2n−6，9 位元 12 vs 公開 8），零測試用 X + `multi_controlled_x`，不要用 `flip_if_equal`。
2. 若 dqi 想自製：GF 乘法不要用 `ixor_gf2_mul`（63），要找 42 的寫法（公開 d856 裡有）；掃描段用零測試 + `gf2_phase_by_product` 的組合（都已實測是 11 和 0）。
3. 想再挖的話：用 `bench_blocks.py` 的 `run()` 量 `iadd(..., btol=...)` 的省法，看它是否能取代 invsqrt 某些列的寬度。
- dqi.kmx（1.5 GB）量完已刪；要再分段就重跑 build_refs.py dqi（7.5 秒）。
