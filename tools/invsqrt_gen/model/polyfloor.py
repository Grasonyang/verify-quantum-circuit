"""多項式誤差下限：1/√m ≈ (1 − (1+β)·u + c2·u²)/A，u = √m/A − 1，s = isqrt(m)。
  trunc   A = (s >> sh) << sh（u ≥ 0）
  centred A = ((s >> sh) + 1/2) << sh（原電路的列加的是 2D+1，就是這種，u 有正有負）
相對誤差只跟 u 有關；對全部 x 實際出現的 u，用 LP 找最好的 c2、全域縮放 δ（＝重調角度的整體比例，免費），
以及（可選）線性係數的微調 β（要多一次 u 的移位加法，不是免費）。回報最大 |相對誤差| / 2^-24
（＝佔容許誤差的比例）。這是「其餘算術完全精確」時的下限。

用法：uv run python tools/invsqrt_gen/model/polyfloor.py
"""
import json
import sys

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from ana import XS, isqrt, norm  # noqa: E402

SC = 2.0**24  # 以 2^-24 為單位


def floor_for(u, beta=False):
    """相對誤差 = (1 − (1+β)u + c2 u²)(1+u)(1+δ) − 1 ≈ −βu + (c2−1)u² + c2 u³ + δ（二階小量略去）。
    變數 c = c2 − 1、δ、[β]、E。"""
    u = np.unique(np.round(u, 12))
    cols = [u ** 2 + u ** 3, np.ones_like(u)] + ([-u] if beta else [])
    A = np.stack(cols, axis=1) * SC
    b0 = u ** 3 * SC
    n, k = A.shape
    c = np.zeros(k + 1); c[-1] = 1
    Aub = np.vstack([np.hstack([A, -np.ones((n, 1))]), np.hstack([-A, -np.ones((n, 1))])])
    bub = np.concatenate([-b0, b0])
    r = linprog(c, A_ub=Aub, b_ub=bub, bounds=[(None, None)] * k + [(0, None)], method='highs')
    return {'floor_tol': float(r.x[-1]), 'c2': float(1 + r.x[0]), 'beta': float(r.x[2]) if beta else 0.0}


def main():
    m, k = norm(XS)
    s = isqrt(m)
    sq = np.sqrt(m.astype(np.float64))
    out = {}
    for w in (8, 9, 10):
        sh = 11 - w
        D = s >> sh
        for mode in ('trunc', 'centred'):
            A = (D << sh).astype(np.float64) if mode == 'trunc' else (D + 0.5) * 2.0**sh
            u = sq / A - 1
            for beta in (False, True):
                key = f'w{w}-{mode}' + ('-beta' if beta else '')
                out[key] = {'u_min': float(u.min()), 'u_max': float(u.max()), **floor_for(u, beta)}
                print(key, json.dumps(out[key]), flush=True)
    return out


if __name__ == '__main__':
    import pathlib
    res = main()
    p = pathlib.Path(__file__).resolve().parents[3] / 'out' / 'invsqrt_gen' / 'model' / 'polyfloor.json'
    p.write_text(json.dumps(res, indent=1))
