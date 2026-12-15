"""其他門檻的收尾：向量固定，調 (w >= 0, h >= 0) 讓 lambda_eff 最小，限制 error_2 <= 目標、E_gap >= 下限。

記號：t = s + h（s = sum_b w，h = -H2_I >= 0），h1' = H0 + sum_b z_b u_b u_b^T，z_b = sum_c w_bc t_c。
  E_gap = const + 2 neg + 1/2 sum t^2，lambda_eff^2 = E_gap (2 pos - const)（w、h >= 0 時）。
  連續解的一體向量取 h1' 的特徵向量，所以 error_1 = 0，不用管。
向量固定時 error_2 只需要壓縮後的小矩陣（M = (U U^T)^2、Tp = P Ts P^T，1143 x 1143）：
  error_2^2 = ||Wm^T M Wm||_F^2 - 2 sum_r <w_r, Tp_rr w_r> + ||T||^2
方法：augmented Lagrangian + scipy L-BFGS-B（下界 0），函數與梯度用 torch 在 GPU 上自動微分（fp64）。
最後用官方 dfthc_math.evaluate_dfthc_vectors 複核。

用法：
    .venv/bin/python tools/dfthcsos/fit2_structured/gates.py --start out/fit2_structured/x.npz --slack 2e-4 \
        --out out/fit2_structured/x.gated.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

import core


class Fixed:
    """向量固定後的常數（GPU）。"""

    def __init__(self, tg, U, device="cuda"):
        dt = torch.float64
        self.R, self.B, _ = U.shape
        self.U = torch.tensor(U.reshape(-1, core.N), device=device, dtype=dt)
        sym = core.Sym(device, dt)
        P = sym.outer(self.U)
        Ts = torch.tensor(tg["Ts"], device=device, dtype=dt)
        Tp = P @ Ts @ P.T
        self.Tp_rr = torch.stack([Tp[r * self.B:(r + 1) * self.B, r * self.B:(r + 1) * self.B] for r in range(self.R)])
        self.M = P @ P.T
        self.TT = tg["TT"]
        self.H0 = torch.tensor(tg["H0"], device=device, dtype=dt)
        self.const = tg["const"]
        del Ts, P

    def evaluate(self, w, h):
        """torch 純量：e2sq、E_gap、pos、lam2（= lambda_eff^2）。w (R,B,C)、h (R,C)。"""
        R, B, C = w.shape
        # Wm 是區塊對角的：M Wm 只需要 M 的對應欄，比整塊相乘省 9 倍
        MW = torch.einsum("irb,rbc->irc", self.M.reshape(R * B, R, B), w).reshape(R, B, R * C)
        gram = torch.einsum("rbc,rbk->rck", w, MW).reshape(R * C, R * C)
        lin = torch.einsum("rbc,rbd,rdc->", w, self.Tp_rr, w)
        e2sq = torch.sum(gram * gram) - 2 * lin + self.TT
        t = w.sum(dim=1) + h
        z = torch.einsum("rbc,rc->rb", w, t).reshape(-1)
        h1 = self.H0 + (self.U.T * z) @ self.U
        lam = torch.linalg.eigvalsh(h1.cpu()).to(h1.device)  # 76 x 76：CPU 上比 GPU 快很多
        pos, neg = lam.clamp_min(0).sum(), (-lam).clamp_min(0).sum()
        E_gap = self.const + 2 * neg + 0.5 * torch.sum(t * t)
        return e2sq, E_gap, pos, E_gap * (2 * pos - self.const)


def refit(tg, U, w, h, e2_target, margin=1e-6, rounds=10, iters=400, rho=1e4, log=core.log, device="cuda"):
    """回傳 (w, h)。限制用正規化的 c <= 0：c1 = e2sq / target^2 - 1，c2 = 1 - E_gap / (floor + margin)。"""
    fx = Fixed(tg, U, device)
    shape = w.shape
    nw = w.size
    gap = core.EGAP_FLOOR + margin
    scale = 2 * gap
    mu = np.zeros(2)

    def terms(x):
        xt = torch.tensor(x, device=device, dtype=torch.float64, requires_grad=True)
        e2sq, E_gap, pos, lam2 = fx.evaluate(xt[:nw].reshape(shape), xt[nw:].reshape(shape[0], shape[2]))
        c = torch.stack([e2sq / e2_target**2 - 1, 1 - E_gap / gap])
        return xt, lam2 / scale, c, (e2sq, E_gap, pos, lam2)

    x = np.concatenate([w.ravel(), h.ravel()])
    last = np.inf
    for rnd in range(rounds):
        def fun(x):
            xt, f, c, _ = terms(x)
            mu_t = torch.tensor(mu, device=device)
            act = (mu_t + rho * c).clamp_min(0)
            val = f + torch.sum(act * act - mu_t * mu_t) / (2 * rho)
            val.backward()
            return float(val), xt.grad.cpu().numpy()

        res = minimize(fun, x, jac=True, method="L-BFGS-B", bounds=[(0, None)] * x.size,
                       options={"maxiter": iters, "maxcor": 30, "ftol": 0, "gtol": 1e-12})
        x = res.x
        with torch.no_grad():
            _, _, c, (e2sq, E_gap, pos, lam2) = terms(x)
        c = c.cpu().numpy()
        mu = np.maximum(0, mu + rho * c)
        viol = float(np.max(np.maximum(c, 0)))
        log(f"  第 {rnd + 1} 輪：lambda_eff = {float(lam2) ** 0.5:.6f}  pos = {float(pos):.4f}  "
            f"error_2 = {float(e2sq) ** 0.5:.6f}  E_gap = {float(E_gap):.7f}  違反 {viol:.2e}  rho {rho:g}（{res.nit} 步）")
        if viol > 0.25 * last:
            rho *= 4
        last = viol
    return x[:nw].reshape(shape), x[nw:].reshape(shape[0], shape[2])


def init_h(tg, U, w, iters=300, device="cuda"):
    """h 的起點：只動 h >= 0，最小化 E_gap（對 t 是凸的），再讓它貼到下限以上。"""
    fx = Fixed(tg, U, device)
    wt = torch.tensor(w, device=device, dtype=torch.float64)

    def fun(x):
        xt = torch.tensor(x, device=device, dtype=torch.float64, requires_grad=True)
        E = fx.evaluate(wt, xt.reshape(w.shape[0], w.shape[2]))[1]
        E.backward()
        return float(E), xt.grad.cpu().numpy()

    x0 = np.full(w.shape[0] * w.shape[2], 0.5)
    res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=[(0, None)] * x0.size,
                   options={"maxiter": iters, "maxcor": 30})
    return res.x.reshape(w.shape[0], w.shape[2]), float(res.fun)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--start", type=Path, required=True)
    ap.add_argument("--slack", type=float, default=2e-4, help="error_2 的限制 = 起點的 error_2 + slack")
    ap.add_argument("--e2-target", type=float, help="直接指定 error_2 的限制（優先於 --slack）")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--device", default="cuda", help="cpu 也可以（每次評估約 0.05 秒），不佔 GPU")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.device == "cuda":
        core.setup_gpu()
    tg = core.load_target()
    U, w, _ = core.load_ckpt(args.start)
    U = U / np.linalg.norm(U, axis=-1, keepdims=True)
    w = np.clip(w, 0, None)
    e2_0 = core.metrics(tg, U, w)["e2"]
    target = args.e2_target or (e2_0 + args.slack)
    h, Emin = init_h(tg, U, w, device=args.device)
    core.log(f"{w.shape} 起點 error_2 = {e2_0:.6f}；只調 h 的最小 E_gap = {Emin:.6f}（下限 {core.EGAP_FLOOR}）；"
             f"error_2 限制 {target:.6f}")
    w, h = refit(tg, U, w, h, target, rounds=args.rounds, iters=args.iters, device=args.device)
    off = core.official(tg, U, w, -h)
    res = {k: float(off[k]) for k in ("error_1", "error_2", "E_gap", "Lambda", "lambda_eff")}
    res["lambda_eff_vs_public_pct"] = 100 * (res["lambda_eff"] / core.LAMBDA_EFF_PUBLIC - 1)
    res["e2_unconstrained"] = e2_0
    res["shape"] = list(w.shape)
    core.log("官方（連續）：" + json.dumps(res))
    V1 = core.one_body_vectors(tg, U, w, -h)
    core.save_ckpt(args.out, U, w, -h, V1=V1, official=json.dumps(res))
    with args.out.with_suffix(".json").open("w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
