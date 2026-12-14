"""用線性規劃重調 rotation 角度，看一份電路的算術誤差「最多能救回多少」。

輸入是 check.py 存的 .npz（每個 x 的 rotation 位元與總相位）。相位對角度是線性的：
    新誤差(x) = 舊誤差(x) + Σ_j 位元_j(x) × 角度變化_j
LP：最大化 M，使所有 x 都滿足 |新誤差| ≤ tol(x) − M。M > 0 表示全部過關。
大誤差的 x（> 1e-6 圈，是相位修補或還原壞掉，不是算術）先排除，另外報數量。
做法（cutting plane）改寫自本 repo 的 tools/invsqrt_angle_fit.py。

用法：uv run python tools/invsqrt_gen/refit.py out/invsqrt_gen/chk-r17.npz [離群門檻，例如 10]
"""
import sys

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from errstat import reference  # noqa: E402


def solve(s, r, t, bound=2.0**40):
    scale = 2.0**-40
    k, n = s.shape
    c = np.zeros(n + 1)
    c[-1] = -1.0
    ones = np.ones((k, 1))
    a = np.vstack([np.hstack([s, ones]), np.hstack([-s, ones])])
    b = np.concatenate([(t - r) * scale, (t + r) * scale])
    res = linprog(c, A_ub=a, b_ub=b, bounds=[(-bound * scale, bound * scale)] * n + [(None, None)], method='highs')
    if not res.success:
        raise RuntimeError(res.message)
    return res.x[:n] / scale, res.x[-1] / scale


def main():
    d = np.load(sys.argv[1])
    n = int(d['n'])
    bits = np.unpackbits(d['bits'], axis=1, count=n).astype(np.float32)
    target, tol = reference(n)
    r_all = (d['theta'] - target).view(np.int64).astype(np.float64)
    tol_all = tol.astype(np.float64)
    ok = np.abs(r_all) / 2**64 <= 1e-6
    print(f'排除大誤差的 x：{int((~ok).sum())} 個')
    if len(sys.argv) > 2:
        # 另外排除 誤差/容許 超過門檻的離群 x（例如高位元整個翻掉的），只看其餘能不能救
        out = ok & (np.abs(r_all) / tol_all > float(sys.argv[2]))
        print(f'另外排除 誤差/容許 > {sys.argv[2]} 的 x：{int(out.sum())} 個')
        ok &= ~out
    s_t = bits.T[ok]
    r, tolf = r_all[ok], tol_all[ok]
    m0 = (tolf - np.abs(r)).min()
    print(f'目前角度：最小餘裕 {m0 / 2**64:.4e} 圈，最大 誤差/容許 {(np.abs(r) / tolf).max():.4f}，超標 {int((np.abs(r) > tolf).sum())}')
    active = set(np.argsort(tolf - np.abs(r))[:4000].tolist())
    for it in range(60):
        idx = np.array(sorted(active))
        delta, m_lp = solve(s_t[idx].astype(np.float64), r[idx], tolf[idx])
        new = r + s_t @ delta.astype(np.float32).astype(np.float64) if False else r + (s_t.astype(np.float64) @ delta)
        margin = tolf - np.abs(new)
        worst = np.argsort(margin)[:2000]
        add = [i for i in worst.tolist() if margin[i] < m_lp - abs(m_lp) * 1e-9 and i not in active]
        print(f'  第 {it} 輪：active {len(idx)}，LP 餘裕 {m_lp / 2**64:.4e}，全部 x 最小餘裕 {margin.min() / 2**64:.4e}，加入 {len(add)}', flush=True)
        if not add:
            break
        active.update(add)
    ratio = np.abs(new) / tolf
    print(f'重調後：最小餘裕 {margin.min() / 2**64:.4e} 圈，最大 誤差/容許 {ratio.max():.4f}，超標 {int((ratio > 1).sum())}，'
          f'誤差/容許 > 2 的 x：{int((ratio > 2).sum())}')


if __name__ == '__main__':
    main()
