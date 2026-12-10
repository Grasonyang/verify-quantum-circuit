"""權重擬合：向量固定，求 (w >= 0, h >= 0) 讓 lambda_eff 最小，且三道門檻留餘量。

問題（記號見 model.py）：
    最小化  lambda_eff^2 = E_gap * (2 * Lambda - E_gap)
    限制    error_1 <= 0.020 - margin
            error_2 <= 0.020 - margin
            E_gap   >= 3.914898 + margin
            （Lambda > 49 離得很遠，最後只檢查）

方法（作者自己的寫法，不是抄公開 notebook）：
  1. fit_error2：只看 error_2，用 L-BFGS-B（下界 0）擬合 w。
  2. refine：augmented Lagrangian（PHR 形式）+ L-BFGS-B，三個限制一起處理。
  3. land：最後用牛頓投影把限制精確落在「門檻 - margin」上，保證餘量。

公開 notebook（goodpjw2008 的 SQP、平滑一範數）的作法只拿來理解問題，
這裡沒有複製它們的程式。
"""

import numpy as np
from scipy.optimize import minimize

import model

ERROR_LIMIT = 0.020  # 官方 ERROR_1_THRESHOLD = ERROR_2_THRESHOLD
E_GAP_FLOOR = 3.914898  # 官方 E_GAP_FLOOR（嚴格大於）
LAMBDA_FLOOR = 49.0  # 官方 LAMBDA_FLOOR（嚴格大於）


def pack(w, h):
    return np.concatenate([w.ravel(), h.ravel()])


def unpack(x, shape):
    R, B, C = shape
    return x[: R * B * C].reshape(R, B, C), x[R * B * C:].reshape(R, C)


def fit_error2(pb, w0, iters=20000, log=print):
    """只擬合 error_2：w >= 0 的 L-BFGS-B。"""
    shape = w0.shape

    def fun(x):
        value, grad = model.error2(pb, x.reshape(shape))
        return value, grad.ravel()

    count = [0]

    def report(xk):
        count[0] += 1
        if count[0] % 2000 == 0:
            log(f"  error_2 擬合 {count[0]:6d} 步：error_2 = {np.sqrt(fun(xk)[0]):.6f}")

    res = minimize(fun, w0.ravel(), jac=True, method="L-BFGS-B",
                   bounds=[(0, None)] * w0.size, callback=report,
                   options={"maxiter": iters, "maxcor": 30, "ftol": 0, "gtol": 0})
    return res.x.reshape(shape)


class Targets:
    """三道門檻減掉 margin 之後的目標值。"""

    def __init__(self, margin):
        self.margin = margin
        self.e1 = ERROR_LIMIT - margin
        self.e2 = ERROR_LIMIT - margin
        self.gap = E_GAP_FLOOR + margin

    def constraints(self, m):
        """正規化的限制值 c_i，c_i <= 0 代表滿足。"""
        return np.array([
            m["e1sq"] / self.e1**2 - 1,
            m["e2sq"] / self.e2**2 - 1,
            1 - m["E_gap"] / self.gap,
        ])

    def constraint_grads(self, m):
        g = m["grad"]
        gap_w = 2 * g["neg"][0] + 0.5 * g["t2"][0]
        gap_h = 2 * g["neg"][1] + 0.5 * g["t2"][1]
        return [
            pack(*g["e1sq"]) / self.e1**2,
            pack(*g["e2sq"]) / self.e2**2,
            -pack(gap_w, gap_h) / self.gap,
        ]

    def margins(self, m):
        """離官方門檻還有多少（正的才算過）。"""
        return {
            "error_1": ERROR_LIMIT - m["error_1"],
            "error_2": ERROR_LIMIT - m["error_2"],
            "E_gap": m["E_gap"] - E_GAP_FLOOR,
            "Lambda": m["Lambda"] - LAMBDA_FLOOR,
        }


def objective(m, scale):
    """lambda_eff^2 / scale 與它的梯度（pack 成一條）。"""
    g = m["grad"]
    E, L = m["E_gap"], m["Lambda"]
    # lambda_eff^2 = E (2L - E)：d = (2L - 2E) dE + 2E dL
    dE = [2 * g["neg"][k] + 0.5 * g["t2"][k] for k in (0, 1)]
    dL = [g["pos"][k] + g["neg"][k] + 0.25 * g["t2"][k] for k in (0, 1)]
    grad = pack(*[(2 * L - 2 * E) * dE[k] + 2 * E * dL[k] for k in (0, 1)])
    return m["lambda_eff"] ** 2 / scale, grad / scale


def estimate_multipliers(pb, x, shape, targets, scale):
    """在 x 估計 Lagrange 乘子：mu >= 0 讓 grad f + sum mu_i grad c_i 最小（非負最小平方）。"""
    from scipy.optimize import nnls

    m = model.evaluate(pb, *unpack(x, shape))
    _, grad_f = objective(m, scale)
    free = x > 0  # 貼在下界 0 的座標不算
    J = np.array(targets.constraint_grads(m))[:, free]
    mu, _ = nnls(J.T, -grad_f[free])
    return mu


def refine(pb, w, h, targets, rounds=12, iters=1500, rho=1e4, log=print):
    """Augmented Lagrangian：每輪用 L-BFGS-B 解一次無限制問題，再更新乘子。"""
    shape = w.shape
    x = pack(w, h)
    scale = 2 * targets.gap  # 讓目標的量級約等於 pos + 280
    mu = estimate_multipliers(pb, x, shape, targets, scale)
    log(f"  起始乘子估計 mu = {np.array2string(mu, precision=3)}")
    last_violation = np.inf
    for rnd in range(rounds):
        def fun(x):
            m = model.evaluate(pb, *unpack(x, shape))
            f, grad = objective(m, scale)
            c = targets.constraints(m)
            cg = targets.constraint_grads(m)
            for i in range(3):
                active = mu[i] + rho * c[i]
                if active > 0:
                    f += (active**2 - mu[i] ** 2) / (2 * rho)
                    grad = grad + active * cg[i]
                else:
                    f -= mu[i] ** 2 / (2 * rho)
            return f, grad

        res = minimize(fun, x, jac=True, method="L-BFGS-B", bounds=[(0, None)] * x.size,
                       options={"maxiter": iters, "maxcor": 30, "ftol": 0, "gtol": 1e-12})
        x = res.x
        m = model.evaluate(pb, *unpack(x, shape), with_grad=False)
        c = targets.constraints(m)
        mu = np.maximum(0, mu + rho * c)
        violation = np.max(np.maximum(c, 0))
        log(f"  第 {rnd + 1:2d} 輪：lambda_eff = {m['lambda_eff']:.9f}  pos = {m['pos']:.6f}  "
            f"error_1 = {m['error_1']:.9f}  error_2 = {m['error_2']:.9f}  E_gap = {m['E_gap']:.9f}  "
            f"mu = {np.array2string(mu, precision=3)}  rho = {rho:g}")
        if violation > 0.25 * last_violation:
            rho *= 4
        last_violation = violation
    return unpack(x, shape)


def land(pb, w, h, targets, steps=30, near=1e-4, aim=-1e-9, log=print):
    """牛頓投影：把貼近目標的限制（c_i > -near）都移到 c_i = aim（略小於 0）。

    已經滿足但還有一點空隙的限制也一起移過去：在最佳點上乘子為正，
    把空隙用掉會讓 lambda_eff 再小一點。
    只動目前不在下界 0 上的座標，避免把 w 或 h 推成負的。
    """
    shape = w.shape
    x = pack(w, h)
    for step in range(steps):
        m = model.evaluate(pb, *unpack(x, shape))
        c = targets.constraints(m)
        active = [i for i in range(3) if c[i] > -near]
        log(f"  投影第 {step + 1} 步：c = {np.array2string(c, precision=3)}")
        if np.all(c <= 0) and all(abs(c[i] - aim) < 1e-10 for i in active):
            return unpack(x, shape)
        free = x > 0
        J = np.array([g * free for g in targets.constraint_grads(m)])[active]
        delta = J.T @ np.linalg.solve(J @ J.T, c[active] - aim)
        x = np.maximum(x - delta, 0)
    m = model.evaluate(pb, *unpack(x, shape))
    if np.all(targets.constraints(m) <= 0):
        return unpack(x, shape)
    raise RuntimeError("land 沒有在限定步數內讓三個限制都滿足")
