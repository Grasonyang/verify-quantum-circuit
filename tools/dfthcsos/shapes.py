"""形狀掃描（issue #9）：對 (R, B, C, brot, J) 逐點算 T、Q，找出比目前便宜的形狀。

heuristic 部分（state prep、Givens）用 costs.py 精確算：它是階梯函數，不能線性外推。
loader 的 Toffoli 沒有電路就不知道，這裡只能「估計」，從目前的 3,220/趟 換算，兩種模型：
  - linear：和「位址數 x 每個位址的位元數」成正比（task 指定的換算）。
      3220 * (A / 1219) * (K * J * brot) / (75 * 7)，A = 76 + R*B，K = ceil(75 / J)
  - sqrt：目前的 loader（ozertuu）是把 word 當成 selection 的布林函數做邏輯合成
    （CX 很多、CCX 很少、HMR 量測反計算），一個電路的 Toffoli 約 205～244，
    接近 sqrt(位址數 x 輸出位元數) = sqrt(1219 * 35) = 206。所以每個電路按 sqrt 換算：
      3220 * (K / 15) * sqrt(A * J * brot / (1219 * 35))
兩種都是估計；縮小形狀時 sqrt 比較保守（省得比較少），所以判斷「便宜多少」用兩者中較貴的。

break-even lambda_eff：cost 和目前一樣時的 lambda_eff = 46.8625 * T0 Q0 / (T Q)。
分解只要 refit 到低於它，就比目前便宜。

lambda_eff 幾乎不會隨形狀改變（推導見 model.py）：
  lambda_eff^2 = E_gap * (2 * pos - const)，const = E_upper - ecore + eta * beta_1 = -559.1325
const 只由官方固定的位移 S、beta_1 決定，和提交無關；pos >= 0、E_gap > 3.914898，所以
任何形狀、任何分解都有 lambda_eff > sqrt(3.914898 * 559.1325) = 46.7862（LAMBDA_LOWER_BOUND）。
目前 46.8625 只比它高 0.17%。所以「同樣的 lambda_eff」幾乎一定成立，
形狀能不能用只看 error_1、error_2 過不過得了門檻（feasibility.py）。

用法：
    .venv/bin/python tools/dfthcsos/shapes.py               # 單一參數的效果 + 便宜 >= 3% 的形狀
    .venv/bin/python tools/dfthcsos/shapes.py --min-saving 0.05 --top 40
"""

import argparse
import itertools
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import costs  # noqa: E402

# 目前最佳（#8）：(R, B, C, brot) = (9, 127, 45, 7)，J = 5
BASE = {"R": 9, "B": 127, "C": 45, "brot": 7, "J": 5}
BASE_LOADER = 3220  # 一趟的 Toffoli（15 個電路合計）
BASE_LAMBDA = 46.8625285690
BASE_T, BASE_Q = 12862, 405
BASE_COST = 244_112_066.19
LAMBDA_LOWER_BOUND = 46.78617959  # sqrt(3.914898 * 559.1324731)，見檔頭
QUBIT_CAP = 128  # 官方：每個 ANGLE 電路最多 128 qubit
N = costs.N_ORBITALS
NUM_ANGLES = N - 1  # 每個位址 75 個 word


def addresses(R, B):
    return N + R * B


def loader_estimate(R, B, brot, J):
    """loader 一趟 Toffoli 的兩種估計（見檔頭）。只是估計，真正的數字要 #11 編出來才知道。"""
    A0 = addresses(BASE["R"], BASE["B"])
    K0 = math.ceil(NUM_ANGLES / BASE["J"])
    bits0 = BASE["J"] * BASE["brot"]
    A, K = addresses(R, B), math.ceil(NUM_ANGLES / J)
    linear = BASE_LOADER * (A / A0) * (K * J * brot) / (K0 * bits0)
    sqrt = BASE_LOADER * (K / K0) * math.sqrt(A * J * brot / (A0 * bits0))
    return {"linear": linear, "sqrt": sqrt}


def loader_qubits(R, B, brot, J):
    """loader 用滿 128 qubit（和目前一樣）；它的暫存遠小於內層 state prep，不影響 Q。"""
    if costs.selection_bits(R, B) + J * brot > QUBIT_CAP:
        raise ValueError("selection + word 已超過 128 qubit")
    return QUBIT_CAP


def evaluate(R, B, C, brot, J):
    """一個形狀：heuristic 的 T、Q（精確）+ 兩種 loader 估計下的 T、Q、相對成本與 break-even lambda_eff。"""
    est = loader_estimate(R, B, brot, J)
    row = {"R": R, "B": B, "C": C, "brot": brot, "J": J}
    for name, lt in est.items():
        c = costs.total_costs(R, B, C, brot, J, lt, loader_qubits(R, B, brot, J))
        ratio = c["T"] * c["Q"] / (BASE_T * BASE_Q)
        row[name] = {"loader": lt, "T": c["T"], "Q": c["Q"], "ratio": ratio,
                     "break_even": BASE_LAMBDA / ratio}
    row["heuristic_T"] = c["toffoli"]
    # 保守：兩種估計中較貴的那個
    row["worst"] = max(row["linear"], row["sqrt"], key=lambda x: x["ratio"])
    return row


def scan(R_range, B_range, C_range, brot_range, J_range):
    rows = []
    for R, B, C, brot, J in itertools.product(R_range, B_range, C_range, brot_range, J_range):
        try:
            rows.append(evaluate(R, B, C, brot, J))
        except ValueError:
            continue  # 內層 QROAM 或 128 qubit 的限制不成立
    return rows


def fmt(row):
    w = row["worst"]
    return (f"({row['R']:2d},{row['B']:3d},{row['C']:2d},{row['brot']}) J={row['J']}  "
            f"heurT={row['heuristic_T']:5d}  loader lin/sqrt={row['linear']['loader']:6.0f}/{row['sqrt']['loader']:6.0f}  "
            f"T={w['T']:7.0f} Q={w['Q']:3d}  "
            f"TQ lin {row['linear']['ratio'] - 1:+7.2%}  sqrt {row['sqrt']['ratio'] - 1:+7.2%}  "
            f"break-even lambda_eff {w['break_even']:.3f}")


def loader_break_even(R, B, C, brot, J, saving=0.0):
    """形狀與 lambda_eff 不變時，loader 一趟最多能用幾個 Toffoli，cost 才會比目前低 saving。

    Q 不看 loader 的 Toffoli，所以 T 的上限 = (1 - saving) * T0 Q0 / Q，loader = (T - heuristic) / 2。
    """
    c = costs.total_costs(R, B, C, brot, J, 0, loader_qubits(R, B, brot, J))
    T_max = (1 - saving) * BASE_T * BASE_Q / c["Q"]
    per_pass = (T_max - c["toffoli"]) / 2
    return {"Q": c["Q"], "per_pass": per_pass, "per_circuit": per_pass / math.ceil(NUM_ANGLES / J)}


def main():
    parser = argparse.ArgumentParser(description="dfthcsos 形狀掃描（#9）")
    parser.add_argument("--min-saving", type=float, default=0.03, help="只列出保守估計省 >= 這個比例的形狀")
    parser.add_argument("--top", type=int, default=30)
    args = parser.parse_args()

    print("== 單一參數的效果（其他維持 (9,127,45,7) J=5）==")
    singles = [("C", [44, 43, 42, 40, 38, 35]), ("B", [126, 112, 111, 96, 95, 80, 79]), ("R", [8, 7]),
               ("brot", [6, 5]), ("J", [3, 4, 6, 7, 8])]
    for key, values in singles:
        for v in values:
            print(fmt(evaluate(**{**BASE, key: v})))

    print("\n== 只換 J（分解與 word 都不變，只要 #11 重編 loader）：loader 一趟要壓到多少 Toffoli ==")
    print(f"目前 J=5：15 個電路共 {BASE_LOADER}，平均每個 {BASE_LOADER / 15:.1f}")
    for J in range(2, 11):
        even = loader_break_even(9, 127, 45, 7, J)
        save3 = loader_break_even(9, 127, 45, 7, J, saving=0.03)
        print(f"J={J:2d}  K={math.ceil(NUM_ANGLES / J):2d}  Q={even['Q']}  打平：一趟 <= {even['per_pass']:6.0f}"
              f"（每個電路 {even['per_circuit']:5.1f}）  省 3%：一趟 <= {save3['per_pass']:6.0f}"
              f"（每個電路 {save3['per_circuit']:5.1f}）")

    print(f"\n== B 的階梯（9,B,45,7）：內層 QROAM 的 ceil((B+1)/16) 在 B = 111、95、79 換階 ==")
    for B in range(90, 128):
        r = evaluate(9, B, 45, 7, 5)
        print(f"B={B:3d}  heurT={r['heuristic_T']}  Q={r['sqrt']['Q']}  TQ sqrt {r['sqrt']['ratio'] - 1:+.2%}")

    rows = scan(range(6, 11), range(64, 128), range(30, 46), range(5, 8), range(3, 9))
    good = [r for r in rows if r["worst"]["ratio"] <= 1 - args.min_saving]
    print(f"\n== 掃描 {len(rows)} 個形狀，保守估計省 >= {args.min_saving:.0%} 的有 {len(good)} 個 ==")
    # 每個 (R, brot, J) 只列「改動最少」的：C 最大、B 最大
    least = {}
    for r in sorted(good, key=lambda r: (-r["C"], -r["B"])):
        key = (r["R"], r["brot"], r["J"])
        least.setdefault(key, r)
    print("每個 (R, brot, J) 改動最少（C、B 最大）的形狀：")
    for r in sorted(least.values(), key=lambda r: r["worst"]["ratio"])[: args.top]:
        print(fmt(r))


if __name__ == "__main__":
    main()
