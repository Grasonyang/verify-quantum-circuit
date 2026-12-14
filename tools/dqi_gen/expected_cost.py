"""dqi 的期望成本：把「低 weight 門檻造成的失敗」換算成和 Toffoli 同一個單位。

成本 = R(eps+) × Q² × T；失敗 k 發時 eps+ 是 Clopper–Pearson 上界（信心 1 − 2^-128），用官方驗證程式自己的函式算。
這裡假設唯一的失敗來源是「weight ≤ cutoff 的輸入一定失敗」，k 服從 Poisson(102400 × P(w ≤ cutoff))。
用法：python tools/dqi_gen/expected_cost.py --q 889 --t 333141.2 --cutoff 17 [--extra 0.0]
      --extra：其他來源的期望失敗數（例如 d856 的 B 類 0.47）
"""
import argparse
import math
import sys
from pathlib import Path

import kickmix as km  # noqa: F401

sys.path.insert(0, str(Path.home() / '.datasets/google-vqcc/data/verifiers/dqi'))
import verify_submission_dqi as ver  # noqa: E402

N = 102400


def r_factor(k: int) -> float:
    """官方的 R（直接呼叫官方驗證程式裡的兩個函式）。"""
    return ver.repetition_overhead(ver.clopper_pearson_upper_bound(k, N))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--q', type=int, required=True)
    ap.add_argument('--t', type=float, required=True)
    ap.add_argument('--cutoff', type=int, required=True, help='weight ≤ cutoff 的輸入會失敗（0 表示沒有）')
    ap.add_argument('--extra', type=float, default=0.0)
    a = ap.parse_args()
    spec = ver.ProblemSpecDQI.benchmark_instance()
    p = ver.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    p = p / p.sum()
    # weight 0 的輸入沒有錯誤，一律通過
    pf = float(p[1:a.cutoff + 1].sum())
    lam = N * pf + a.extra
    er = sum(math.exp(-lam) * lam ** k / math.factorial(k) * r_factor(k) for k in range(60))
    r0 = r_factor(0)
    cost0 = r0 * a.q ** 2 * a.t
    print(f'P(1 ≤ w ≤ {a.cutoff}) = {pf:.3e}；期望失敗數/次 = {lam:.4f}')
    print(f'R(0) = {r0:.6f}；E[R] = {er:.6f}（+{(er / r0 - 1) * 100:.4f}%）')
    print(f'零失敗成本 = {cost0:,.0f}；期望成本 = {er * a.q ** 2 * a.t:,.0f}')
    print(f'失敗的代價換成 Toffoli = {(er / r0 - 1) * a.t:.1f} T；等效每發 T = {er / r0 * a.t:.1f}')


if __name__ == '__main__':
    main()
