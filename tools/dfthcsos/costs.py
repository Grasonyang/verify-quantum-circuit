"""dfthcsos 的成本計算機：由形狀 (R, B, C, brot) 與 loader 的量算出 T、Q 與 cost。

官方 score（SCORING_README.md「Scoring」）：

    cost = lambda_eff * T_total * Q_total

    T_total = loader 的 Toffoli（正向 + 反向兩趟）
            + 外層 state prep + 內層 state prep        （SpinFreeData_V1 的公式）
            + Givens 旋轉 2 * (N - 1) * (2 * brot - 1)
    Q_total = 外層 persistent + 內層 persistent
            + J * brot                                 （word 暫存器，一直活著）
            + max(外層 temp, 內層 temp, loader temp)    （暫存 qubit 共用）

state prep 的部分只看形狀，不看電路，所以換形狀（#9）時可以先用這裡估成本。
loader 的兩個數（每趟 Toffoli、qubit 數）要由電路決定，這裡當參數給。

公式照抄官方 scoreinfra/costs_prepare.py 的 SpinFreeData_V1（N = 76、chi = 10），
改寫成一步一步的小函式；test_costs.py 拿官方模組逐一比對。

用法：
    .venv/bin/python tools/dfthcsos/costs.py 9 127 45 7 --J 5 --loader-toffoli 3220 --loader-qubits 128
"""

import argparse
import math

import numpy as np

N_ORBITALS = 76  # FeMoCo76o113e 的 N
KEEP_BITS = 10  # chi：alias sampling 的 keep 位元數，官方固定 10


def ceil_log2(x):
    """ceil(log2(x))，和官方一樣用浮點的 log2。"""
    return math.ceil(math.log2(x))


def qrom_cost(L, word_bits):
    """官方的 QR(L, M1)：QROAM 讀 L 筆、每筆 word_bits 位元的最佳 k 與 Toffoli 數。

    成本 = L / 2^k + word_bits * (2^k - 1)，k 取 0.5 * log2(L / word_bits) 的上下整數中較小者。
    """
    k = max(0.5 * np.log2(L / word_bits), 0)
    candidates = [np.floor(k), np.ceil(k)]
    values = [L / 2.0**kk + word_bits * (2.0**kk - 1) for kk in candidates]
    best = int(np.argmin(values))  # 平手時取前一個（floor），和 np.argmin 一樣
    return int(candidates[best]), int(np.ceil(values[best]))


def qrom_uncompute_cost(L):
    """官方的 QI(L)：反向（uncompute）QROAM 的最佳 k 與 Toffoli 數。"""
    k = max(0.5 * np.log2(L), 0)
    candidates = [np.floor(k), np.ceil(k)]
    values = [L / 2.0**kk + 2.0**kk - 1 for kk in candidates]
    best = int(np.argmin(values))
    return int(candidates[best]), int(np.ceil(values[best]))


def inner_qroam_k(R, B, C, brot, N=N_ORBITALS, chi=KEEP_BITS):
    """內層 QROAM 的 k：從 Toffoli 最省的 k 往下降，直到暫存 qubit 塞得進旋轉的 persistent ancilla。

    官方的 find_qroam_size_to_minimize_global_temp_ancilla（optimize_qubits=True）。
    """
    b2 = ceil_log2(B) + chi + 1
    k = qrom_cost(R * C * B, b2)[0]
    for k_try in range(k, -1, -1):
        temp = ceil_log2(R * C * math.ceil(B / 2**k_try)) + (2**k_try - 1) * b2
        if temp < brot * (N - 1):
            return k_try
    raise ValueError("找不到能讓內層 QROAM 暫存 qubit 夠少的 k")


def outer_state_prep(R, C, N=N_ORBITALS, chi=KEEP_BITS):
    """外層 state prep（含 uncompute）的 Toffoli 與 qubit。"""
    X = N + R * C  # 外層要選的項數：N 個一體項 + R*C 個二體項
    n = ceil_log2(X)
    b1 = n + chi
    k, qrom = qrom_cost(X, b1)
    _, qrom_dag = qrom_uncompute_cost(X)
    toffoli = (
        2 * 4 * n  # uniform 疊加態，正反各一次
        + qrom + b1  # alias sampling
        + qrom_dag + b1 + 1  # alias sampling 的 uncompute
    )
    persistent = (b1 + chi) + (n + 2)
    temporary = ceil_log2(X / 2**k) + 2**k * b1 + max(0, n - 2)
    return {"toffoli": toffoli, "persistent": persistent, "temporary": temporary}


def inner_state_prep(R, B, C, brot, N=N_ORBITALS, chi=KEEP_BITS):
    """內層 state prep（含 uncompute）的 Toffoli 與 qubit。"""
    b2 = ceil_log2(B) + chi + 1
    k_qubits = inner_qroam_k(R, B, C, brot, N, chi)
    # Toffoli 的 k 還要再降到 2^k <= B（qubit 的公式不降，照官方）
    k = k_qubits
    while B < 2**k and k > 0:
        k -= 1
    if B < 2**k:
        raise ValueError(f"內層 state prep 需要 B >= 2^k，B={B}, k={k}")
    RC = R * C
    qroam = RC * math.ceil((B + 1) / 2**k) + 2**k * b2
    _, qroam_dag = qrom_cost(RC, B + 1)
    qroam_dag += (B + 1) + N + b2
    uniform = 4 * ceil_log2(B + 1)
    toffoli = qroam + qroam_dag + 2 * uniform

    persistent = (b2 + chi + ceil_log2(R) + 2) + (ceil_log2(B + 1) + 2)
    temporary = max(0, ceil_log2(B + 1) - 2) + (
        ceil_log2(RC * math.ceil((B + 1) / 2**k_qubits)) + (2**k_qubits - 1) * b2
    )
    return {"toffoli": toffoli, "persistent": persistent, "temporary": temporary}


def givens_toffoli(brot, N=N_ORBITALS):
    """N - 1 個 Givens 旋轉，正反兩趟，每個 2 * brot - 1 個 Toffoli。"""
    return 2 * (N - 1) * (2 * brot - 1)


def heuristic_costs(R, B, C, brot, N=N_ORBITALS, chi=KEEP_BITS):
    """不看電路的部分（state prep + Givens）：只由形狀決定。"""
    outer = outer_state_prep(R, C, N, chi)
    inner = inner_state_prep(R, B, C, brot, N, chi)
    return {
        "outer_toffoli": outer["toffoli"],
        "inner_toffoli": inner["toffoli"],
        "givens_toffoli": givens_toffoli(brot, N),
        "toffoli": outer["toffoli"] + inner["toffoli"] + givens_toffoli(brot, N),
        "persistent_qubits": outer["persistent"] + inner["persistent"],
        "temporary_qubits": max(outer["temporary"], inner["temporary"]),
        "outer_temporary": outer["temporary"],
        "inner_temporary": inner["temporary"],
    }


def selection_bits(R, B, N=N_ORBITALS):
    """loader 的位址暫存器寬度：ceil(log2(N + R*B))，官方不准多給。"""
    return (N + R * B - 1).bit_length()


def total_costs(R, B, C, brot, J, loader_toffoli, loader_qubits, N=N_ORBITALS, chi=KEEP_BITS):
    """整份提交的 T_total 與 Q_total。

    loader_toffoli：一趟（15 個 angle_k 電路依序跑一次）的 Toffoli 數，正反兩趟會乘 2。
    loader_qubits：angle_k 電路的最大 qubit 數（官方上限 128）。
    """
    h = heuristic_costs(R, B, C, brot, N, chi)
    word_qubits = J * brot
    loader_temp = loader_qubits - selection_bits(R, B, N) - word_qubits
    T = 2 * loader_toffoli + h["toffoli"]
    Q = h["persistent_qubits"] + word_qubits + max(h["temporary_qubits"], loader_temp)
    return {**h, "loader_temporary": loader_temp, "T": T, "Q": Q}


def cost(lambda_eff, T, Q):
    """官方的 cost（越低越好）。"""
    return lambda_eff * T * Q


def main():
    parser = argparse.ArgumentParser(description="dfthcsos 的 T、Q 計算機")
    parser.add_argument("R", type=int)
    parser.add_argument("B", type=int)
    parser.add_argument("C", type=int)
    parser.add_argument("brot", type=int)
    parser.add_argument("--J", type=int, default=5, help="每個 loader 載幾個 word（預設 5）")
    parser.add_argument("--loader-toffoli", type=float, default=3220, help="loader 一趟的 Toffoli（預設公開 loader 的 3220）")
    parser.add_argument("--loader-qubits", type=int, default=128, help="loader 的 qubit 數（預設 128）")
    parser.add_argument("--lambda-eff", type=float, help="給了就順便算 cost")
    args = parser.parse_args()
    c = total_costs(args.R, args.B, args.C, args.brot, args.J, args.loader_toffoli, args.loader_qubits)
    for name, value in c.items():
        print(f"{name:>18} = {value}")
    if args.lambda_eff:
        print(f"{'cost':>18} = {cost(args.lambda_eff, c['T'], c['Q']):.8e}")


if __name__ == "__main__":
    main()
