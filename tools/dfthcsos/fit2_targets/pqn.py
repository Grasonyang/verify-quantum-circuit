"""GPU 上的投影式 L-BFGS（變數 >= 0 的邊界用投影處理），取代 scipy 的 L-BFGS-B。

scipy 的 L-BFGS-B 在幾十萬個變數、很多變數貼著邊界時，每一步要花 0.5 秒以上在 CPU 上找 Cauchy 點；
這裡整個迭代都在 GPU 上（兩層迴圈遞推 + Armijo 回溯），每步只花一到兩次函數計算。

做法（projected quasi-Newton 的簡化版）：
  自由變數 = 沒貼邊界，或梯度指向可行方向的變數；只在自由變數上用 L-BFGS 方向，
  沿投影路徑 x(t) = max(x + t d, 0) 回溯到滿足 Armijo 條件。狀態用 fp64，函數可以用 fp32 算。
"""

import torch


def minimize(fun, x0, nonneg, iters, history=30, callback=None, every=500, c1=1e-4, precond=None):
    """fun(x) → (f: float, g: 同形狀張量)。nonneg：bool 張量，True 的變數有 >= 0 的邊界。

    callback(it, x, f) 每 every 步呼叫一次，回傳 True 就停。回傳 (x, f)。
    precond：前置條件，當作 L-BFGS 的起始 Hessian 逆。可以是對角（和 x 同形狀的正數張量，約等於 1 / 曲率），
    或是一個函數 q → H0 q（H0 要對稱正定）。
    """
    x = torch.where(nonneg, x0.clamp_min(0), x0)
    f, g = fun(x)
    S, Y, rho = [], [], []
    fails = 0
    for it in range(1, iters + 1):
        free = ~(nonneg & (x <= 0) & (g >= 0))
        gf = g * free
        q = gf.clone()
        alpha = []
        for s, y, r in zip(reversed(S), reversed(Y), reversed(rho)):
            a = r * torch.dot(s, q)
            alpha.append(a)
            q -= a * y
        if precond is None:
            q *= (torch.dot(S[-1], Y[-1]) / torch.dot(Y[-1], Y[-1])) if S else 1.0 / gf.norm().clamp_min(1e-30)
        else:
            apply = precond if callable(precond) else (lambda v: v * precond)
            if S:
                q = apply(q) * (torch.dot(S[-1], Y[-1]) / torch.dot(apply(Y[-1]), Y[-1]))
            else:
                q = apply(q)
                q = q / q.norm().clamp_min(1e-30)
        for (s, y, r), a in zip(zip(S, Y, rho), reversed(alpha)):
            b = r * torch.dot(y, q)
            q += (a - b) * s
        d = -q * free
        if float(torch.dot(d, gf)) >= 0:  # 不是下降方向：丟掉歷史，改用最陡下降
            S, Y, rho = [], [], []
            d = -gf / gf.norm().clamp_min(1e-30)
        t, ok = 1.0, False
        for _ in range(25):
            xn = x + t * d
            xn = torch.where(nonneg, xn.clamp_min(0), xn)
            fn, gn = fun(xn)
            if fn <= f + c1 * float(torch.dot(g, xn - x)):
                ok = True
                break
            t *= 0.5
        if not ok:
            fails += 1
            S, Y, rho = [], [], []
            if fails > 3:
                break
            continue
        fails = 0
        s, y = xn - x, gn - g
        sy = float(torch.dot(s, y))
        if sy > 1e-12 * float(y.norm() * s.norm()):
            S.append(s)
            Y.append(y)
            rho.append(1.0 / sy)
            if len(S) > history:
                S.pop(0)
                Y.pop(0)
                rho.pop(0)
        x, f, g = xn, fn, gn
        if callback is not None and (it % every == 0 or it == iters):
            if callback(it, x, f):
                break
    return x, f
