"""診斷：沿著預條件梯度方向，比較真實的 loss 曲線和 Gauss-Newton 模型（看 GN 模型準不準）。

用法：.venv/bin/python tools/dfthcsos/fit2_structured/diag_model.py <npz>
"""

import sys

import torch

import core
from lm import Fitter


def main():
    core.setup_gpu()
    tg = core.load_target()
    U, w, _ = core.load_ckpt(sys.argv[1])
    ft = Fitter(tg, U, w, mu=0.0, cg_dtype=torch.float64)
    ft.gauge()
    V, W = ft.V, ft.W
    P, X = ft.build(V, W)
    f, gX, G = ft.heavy(X)
    gV, gW = ft.vjp(V, W, P, gX)
    D, Dinv = ft.make_precond(V, W, P, X, G)
    sV, sW = Dinv(-gV, -gW)
    for name, (aV, aW) in {"both": (sV, sW), "V only": (sV, 0 * sW), "W only": (0 * sV, sW)}.items():
        lin = float((gV * aV).sum() + (gW * aW).sum())
        hV, hW = ft.vjp(V, W, P, ft.gn_X(X, G, ft.jvp(V, W, P, aV, aW)))
        quad = float((hV * aV).sum() + (hW * aW).sum())
        dV, dW = D(aV, aW)
        dquad = float((dV * aV).sum() + (dW * aW).sum())
        print(f"{name}: 1/2 f = {0.5 * f:.6e}  lin = {lin:.4e}  GN 曲率 s^T H s = {quad:.4e}  s^T D s = {dquad:.4e}")
        for a in (1e-3, 1e-2, 0.1, 0.3, 1.0):
            f2 = ft.heavy(ft.build(V + a * aV, W + a * aW)[1])[0]
            actual = 0.5 * (f2 - f)
            model = a * lin + 0.5 * a * a * quad
            curv = 2 * (actual - a * lin) / (a * a)
            print(f"   a = {a:g}: 真實變化 {actual:.4e}  GN 模型 {model:.4e}  由真實值反推的曲率 {curv:.4e}")


if __name__ == "__main__":
    main()
