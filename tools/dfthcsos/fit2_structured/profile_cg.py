"""量 lm.py 各部分的時間（GPU 同步後計時），找 CG 迭代慢在哪裡。

用法：.venv/bin/python tools/dfthcsos/fit2_structured/profile_cg.py [起點 npz]
"""

import sys
import time

import torch

import core
import init
from lm import Fitter


def timeit(name, fn, n=20):
    fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        out = fn()
    torch.cuda.synchronize()
    print(f"{name:28s} {(time.time() - t) / n * 1e3:8.2f} ms")
    return out


def main():
    core.setup_gpu()
    tg = core.load_target()
    if len(sys.argv) > 1:
        U, w, _ = core.load_ckpt(sys.argv[1])
    else:
        U, w = init.make(tg, "rand", 9, 127, 45)
    ft = Fitter(tg, U, w)
    ft.gauge()
    V, W = ft.V, ft.W
    P, X = timeit("build", lambda: ft.build(V, W))
    f, gX, G = timeit("heavy", lambda: ft.heavy(X))
    dV, dW = torch.randn_like(V), torch.randn_like(W)
    dX = timeit("jvp", lambda: ft.jvp(V, W, P, dV, dW))
    hX = timeit("gn_X", lambda: ft.gn_X(X, G, dX))
    timeit("vjp", lambda: ft.vjp(V, W, P, hX))
    for kind in ("kron", "diag"):
        ft.precond = kind
        D, Dinv = timeit(f"make_precond {kind}", lambda: ft.make_precond(V, W, P, X, G))
        timeit(f"  D {kind}", lambda: D(dV, dW))
        timeit(f"  Dinv {kind}", lambda: Dinv(dV, dW))
    timeit("dot", lambda: float((dV * dV).sum() + (dW * dW).sum()))
    for dt in (torch.float32,):
        Xf = X.reshape(-1, core.NS).to(dt)
        Gf, dXf = G.to(dt), dX.reshape(-1, core.NS).to(dt)
        timeit("gn_X fp32", lambda: 2 * (Gf @ dXf + (Xf @ dXf.T) @ Xf))


if __name__ == "__main__":
    main()
