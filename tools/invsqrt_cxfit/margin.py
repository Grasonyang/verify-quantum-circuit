"""rotation 角度的線性規劃：讓最小餘裕 min_x (tol(x) − |誤差(x)|) 最大。

誤差(x) = base(x) + Σ_j θ_j·f_j(x) − target(x)，f_j 是第 j 個 rotation 作用的那個值（0/1）。
x 有 313 萬個，用 cutting plane：LP 只放最緊的幾千個 x，解完對全部 x 精確重算，把違反的加進去。
每一輪都以「目前的整數角度」為中心重新線性化，所以數值誤差不會累積；最後回傳的餘裕是整數精確值。

當模組用：theta, margin, rows = fit(sim, site, phase, theta0)
"""

import numpy as np
from scipy.optimize import linprog

from ksim import MAX_X, UNIT

SCALE = 2.0**26  # LP 內部單位 = 2^-38 圈，讓餘裕大約是 1 的量級


def gather(planes, idx):
    """從位元面取出指定 x 的 bit：回傳 float64[len(idx), n]。"""
    word = idx >> 6
    sh = (idx & 63).astype(np.uint64)
    return ((planes[:, word] >> sh[None, :]) & np.uint64(1)).T.astype(np.float64)


_STRATA = None


def tightest(mg, ef, k):
    """挑餘裕最小的 x：一半全域挑，一半依「x 的級別 × 誤差正負」分層挑，避免全部擠在同一區。"""
    global _STRATA
    if _STRATA is None:
        xs = np.arange(1, MAX_X + 1, dtype=np.int64)
        cls = np.minimum((np.floor(np.log2(xs)).astype(np.int64)) // 2, 10)  # 0..10
        _STRATA = cls
    picks = [np.argpartition(mg, k // 2)[:k // 2]]
    key = _STRATA * 2 + (ef > 0)
    per = max(8, k // 44)
    for s in range(22):
        idx = np.flatnonzero(key == s)
        if len(idx) == 0:
            continue
        if len(idx) <= per:
            picks.append(idx)
        else:
            picks.append(idx[np.argpartition(mg[idx], per)[:per]])
    return np.unique(np.concatenate(picks))


def solve_lp(a, e, t, keep_basis=None):
    """max M  s.t.  |e + a·d| ≤ t − M。回傳 (d, M)；單位同輸入。"""
    k, n = a.shape
    c = np.zeros(n + 1)
    c[-1] = -1.0
    ones = np.ones((k, 1))
    a_ub = np.vstack([np.hstack([a, ones]), np.hstack([-a, ones])])
    b_ub = np.concatenate([t - e, t + e])
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=[(None, None)] * (n + 1), method="highs-ds")
    if res.status != 0:
        return None, None, None
    slack = b_ub - a_ub @ res.x
    tight = np.flatnonzero(np.minimum(slack[:k], slack[k:]) < 1e-6 * max(1.0, abs(res.x[-1])))
    return res.x[:n], res.x[-1], tight


def fit(sim, site, phase, theta0, start_rows=None, n_start=3000, n_add=1500, max_rounds=40, log=None,
        stop_below=None):
    """回傳 (theta 整數 uint64, 最小餘裕 [2^-64 圈，整數精確], 最後的 active rows)。

    start_rows：一開始就放進 LP 的 x 索引（例如上一次的 active rows，熱啟動用）。
    stop_below：LP 的餘裕（上界）已經低於這個值就提早停，回傳的餘裕是當時的精確值。
    """
    res = {"site": site, "phase": phase}
    theta = np.array(theta0, dtype=np.uint64).copy()
    tolf = sim.tol.astype(np.float64)
    best = (None, -(1 << 62), None)
    active = np.zeros(0, dtype=np.int64)
    if start_rows is not None:
        active = np.unique(np.asarray(start_rows, dtype=np.int64))
    for rnd in range(max_rounds):
        m, _, err = sim.margin(res, theta, want_err=True)
        if m > best[1]:
            best = (theta.copy(), int(m), active.copy())
        ef = err.astype(np.float64)
        mg = tolf - np.abs(ef)
        # 把最緊的 x 加進 active（第一輪多放一點）
        k = n_start if rnd == 0 else n_add
        new_active = np.union1d(active, tightest(mg, ef, k))
        if rnd > 0 and len(new_active) == len(active):
            break
        active = new_active
        d, m_lp, tight = solve_lp(gather(site, active), ef[active] / SCALE, tolf[active] / SCALE)
        if d is None:
            break
        m_lp *= SCALE
        if log:
            log(f"    第 {rnd} 輪：active {len(active)}，精確餘裕 {m * UNIT:.4e}，LP 上界 {m_lp * UNIT:.4e}")
        if stop_below is not None and m_lp < stop_below:
            break
        if rnd > 0 and m_lp <= best[1] * (1 + 1e-7) + 64:
            break  # LP 上界已經追上目前的精確值
        step = np.round(d * SCALE).astype(np.int64)
        theta = (theta.view(np.int64) + step).view(np.uint64)
    # 最後一組角度也要算
    m, _ = sim.margin(res, theta)
    if m > best[1]:
        best = (theta.copy(), int(m), active.copy())
    return best


def upper_bound(sim, site, phase, theta0, rows):
    """只用 rows 這些 x 解 LP：得到的餘裕是「全部 x」最佳餘裕的上界（便宜的篩選）。"""
    res = {"site": site, "phase": phase}
    _, _, err = sim.margin(res, np.asarray(theta0, dtype=np.uint64), want_err=True)
    rows = np.asarray(rows, dtype=np.int64)
    d, m_lp, _ = solve_lp(gather(site, rows), err[rows].astype(np.float64) / SCALE,
                          sim.tol[rows].astype(np.float64) / SCALE)
    return None if d is None else m_lp * SCALE
