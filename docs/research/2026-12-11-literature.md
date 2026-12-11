# 外部文獻調查：dqi 與化學有沒有更便宜的構造（2026-12-11）

> 研究 agent（Sonnet）查 2024–2026 年的論文與部落格。結論：**兩題都沒有「5 天內寫得出來、能省 ≥ 3%」的文獻構造。**
> 標「查到」的數字讀自論文；其餘是用 repo 資料推算。

## 白話摘要

- **dqi**：論文裡更省的有限體乘法確實存在（12 位元乘法最少約 44 個 Toffoli，比 Karatsuba 的 63 少），
  但公開最佳電路裡「整塊的乘法」只佔 0.27% 的 Toffoli，其餘 99.7% 是位元級的解碼演算法，所以換乘法幾乎省不到。
- **化學**：最新的 QROM（查表電路）論文把通用查表的成本減半，但我們的 loader 已經比「通用查表」便宜 3 倍以上
  （靠的是數字表的特殊結構，不是通用方法），所以這些論文用不上。

## dqi

| 出處 | 內容 | 對我們 |
|---|---|---|
| arXiv:2510.10967（官方參考做法的論文） | 5.72M Toffoli、約 1,885 qubit，沒有拆元件 | 公開最佳已是 316k，走的是不同演算法 |
| arXiv:2601.15171 | 近線性時間的漸近結果，靠 QRAM | 沒有具體 Toffoli，用不上 |
| Fan–Hasan, "Comments on Five, Six, and Seven-Term Karatsuba-Like Formulae", Table I | 12 項二元多項式乘法 44 個乘積（查到） | 推算 12 位元域乘法 ≲ 44 Toffoli；但 d856 只有 4 個 D16 乘法站點，合計約 850 T（0.27%），每站省 5 只有約 −0.006% |
| arXiv:2501.16136、2511.20618 | Karatsuba 型，m = 16 是 81（查到） | 沒有比現有更低 |
| Chien search | 沒查到更省的量子版本 | 我們每位置 11 Toffoli，已是 13 輸入 AND 加相位的下限 |

## 化學（dfthcsos）

| 出處 | 內容 | 對我們 |
|---|---|---|
| arXiv:2605.20334 "Halving the cost of QROM" | 髒 ancilla 版 QROM 成本約減半（查到公式） | 代入 1,219 個位址、35 位元、≤ 80 個髒 qubit：約 700～900 Toffoli／loader；公開 loader 只要 199～244 |
| arXiv:2610.02321 dense encoding | 主項再減半 | 同上，N 太小時開銷項壓過節省 |
| arXiv:2110.13439、2501.06165（BLISS-THC）、2502.15882 | Givens 旋轉的替代、降 lambda | 我們的 Givens 已是 phase-gradient 做法；lambda_eff 46.86 已近下限 46.79 |

## 結論

沒有可以直接套用的文獻構造。化學唯一的長期方向仍是 repo 自己的「更強的 loader 合成」（tools/dfthcsos/README.md）。
未驗證：Cenk–Özbudak（2010）GF(2^12) 的雙線性複雜度可能比 44 更低，但即使如此，dqi 也只省約 0.01%。
