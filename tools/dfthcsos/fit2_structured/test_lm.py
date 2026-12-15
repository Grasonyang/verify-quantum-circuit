"""lm.py 的檢查（CPU、小形狀）：jvp/vjp 互為轉置、有限差分、對角線、幾步 LM 會下降。

用法：.venv/bin/python tools/dfthcsos/fit2_structured/test_lm.py
"""

import numpy as np
import torch

import core
from lm import Fitter


def main():
    tg = core.load_target()
    rng = np.random.default_rng(0)
    R, B, C = 2, 9, 4
    V = rng.standard_normal((R, B, core.N)) / np.sqrt(core.N)
    W = np.abs(rng.standard_normal((R, B, C))) * 0.3
    ft = Fitter(tg, V, W, device="cpu", log=print)
    ft.gauge()
    V, W = ft.V, ft.W
    P, X = ft.build(V, W)
    f, gX, G = ft.heavy(X)
    ref = float(core.error2sq_torch(ft.Ts, ft.sym, V, W, tg["offsym"]))
    print("error_2^2 展開式 vs 直接殘差:", f, ref)
    assert abs(f - ref) < 1e-8 * ref
    dV, dW = torch.randn_like(V), torch.randn_like(W)
    dX = ft.jvp(V, W, P, dV, dW)
    eps = 1e-6
    X2 = ft.build(V + eps * dV, W + eps * dW)[1]
    print("jvp 有限差分誤差:", float((X2 - X).div(eps).sub(dX).abs().max()))
    assert float((X2 - X).div(eps).sub(dX).abs().max()) < 1e-4 * float(dX.abs().max())
    Y = torch.randn_like(X)
    gV, gW = ft.vjp(V, W, P, Y)
    a, b = float((Y * dX).sum()), float((gV * dV).sum() + (gW * dW).sum())
    print("轉置檢查:", a, b)
    assert abs(a - b) < 1e-9 * abs(a)
    # 梯度：1/2 e2sq 對參數
    gV, gW = ft.vjp(V, W, P, gX)
    f2 = ft.heavy(ft.build(V + eps * dV, W + eps * dW)[1])[0]
    f1 = ft.heavy(ft.build(V - eps * dV, W - eps * dW)[1])[0]
    fd, an = (f2 - f1) / eps / 4, float((gV * dV).sum() + (gW * dW).sum())
    print("梯度有限差分:", fd, an)
    assert abs(fd - an) < 1e-4 * abs(an)
    # 對角線：和 e_i^T H e_i 比幾個
    DV, DW = ft.diag(V, W, P, X, G)
    for (r, b, p) in [(0, 0, 0), (1, 3, 17), (0, 8, 75)]:
        e = torch.zeros_like(V)
        e[r, b, p] = 1
        h = ft.vjp(V, W, P, ft.gn_X(X, G, ft.jvp(V, W, P, e, torch.zeros_like(W))))[0][r, b, p]
        print("diag V", float(h), float(DV[r, b, p]))
        assert abs(float(h) - float(DV[r, b, p])) < 1e-8 * abs(float(h))
    for (r, b, c) in [(0, 0, 0), (1, 3, 2)]:
        e = torch.zeros_like(W)
        e[r, b, c] = 1
        h = ft.vjp(V, W, P, ft.gn_X(X, G, ft.jvp(V, W, P, torch.zeros_like(V), e)))[1][r, b, c]
        print("diag W", float(h), float(DW[r, b, c]))
        assert abs(float(h) - float(DW[r, b, c])) < 1e-8 * abs(float(h))
    e0 = f**0.5
    e1 = ft.run(8, every=1)
    assert e1 < e0
    print("OK")


if __name__ == "__main__":
    main()
