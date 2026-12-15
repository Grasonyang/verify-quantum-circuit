"""其他門檻：向量與 w 固定，只調 h（提交的 H2_I = -h）讓 E_gap 貼住下限、lambda_eff 最小，再用官方函式複核。

    uv run python tools/dfthcsos/fit2_landscape/lamfit.py out/fit2_landscape/xxx_best.npz [--save]

背景：h1' = H0 + sum_rc (s_rc + h_rc) X_rc（s = sum_b w），E_gap = const + 2 neg + 1/2 sum (s + h)^2，
w >= 0、h >= 0 時 lambda_eff^2 = E_gap (2 pos - const)。error_2 和 h 無關，連續時一體向量取 h1' 的
特徵向量所以 error_1 = 0。因此「error_2 訓練完之後」只剩 405 個 h 要解，是小問題（CPU 幾秒）。
w 有負值時 Lambda 會多出 1/2 [(sum|w| + h)^2 - (sum w + h)^2]，lam_terms 已照官方公式算進去。
"""

import core  # 一定要最先 import：它在 numpy 載入前把 BLAS 設成單執行緒
import argparse
import json

import numpy as np
import torch

LAMBDA_REF = 46.8625  # 目前提交的 lambda_eff


def fit_h(tg, U, w, margin=1e-6, iters=400, rho=1e3, rounds=6, log=None):
    """回傳 h (R, C) >= 0。目標 lambda_eff^2 + rho * max(0, floor + margin - E_gap)^2，rho 逐輪放大，最後落在門檻上。"""
    dev = "cpu"
    Ut = torch.tensor(U, dtype=torch.float64, device=dev)
    wt = torch.tensor(w, dtype=torch.float64, device=dev)
    R, B, C = w.shape
    Xm = torch.einsum("rbc,rbp,rbq->rcpq", wt, Ut, Ut)  # (R, C, 76, 76)
    s = wt.sum(dim=1)
    sabs = wt.abs().sum(dim=1)
    H0 = torch.tensor(tg.H0_np, dtype=torch.float64)
    floor = core.E_GAP_FLOOR + margin

    def terms(h):
        t = s + h
        h1 = H0 + torch.einsum("rc,rcpq->pq", t, Xm)
        ev = torch.linalg.eigvalsh(h1)
        pos, neg = ev.clamp_min(0).sum(), (-ev).clamp_min(0).sum()
        E = tg.const + 2 * neg + 0.5 * (t * t).sum()
        Lam = pos + neg + 0.25 * ((sabs + h.abs()) ** 2).sum()
        return E, Lam, pos, neg

    # 起點：讓 h1' 大致半負定的均勻 h（從 0 開始 E_gap 會是幾百）
    q = torch.full((R, C), 1.0, dtype=torch.float64, requires_grad=True)
    for rnd in range(rounds):
        opt = torch.optim.LBFGS([q], lr=1.0, max_iter=iters, history_size=30, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-12, tolerance_change=1e-15)

        def closure():
            opt.zero_grad()
            E, Lam, _, _ = terms(q * q)
            loss = E * (2 * Lam - E) + rho * torch.clamp(floor - E, min=0) ** 2
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            E, Lam, pos, neg = terms(q * q)
        if log:
            log(f"   h 第 {rnd + 1} 輪：E_gap {float(E):.7f} pos {float(pos):.5f} neg {float(neg):.4f} "
                f"lambda_eff {float(torch.sqrt(E * (2 * Lam - E))):.6f} rho {rho:g}")
        rho *= 10
    # 落地：E_gap 還低於門檻時，沿 E_gap 的梯度方向做二分
    h = (q * q).detach()
    E = terms(h)[0]
    if float(E) < floor:
        hq = h.clone().requires_grad_(True)
        g, = torch.autograd.grad(terms(hq)[0], hq)
        lo, hi = 0.0, 1e-6
        while float(terms((h + hi * g).clamp_min(0))[0]) < floor and hi < 1e3:
            hi *= 2
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if float(terms((h + mid * g).clamp_min(0))[0]) < floor:
                lo = mid
            else:
                hi = mid
        h = (h + hi * g).clamp_min(0)
    return h.numpy()


def report(tg, U, w, h):
    """官方連續評估 + 和目前提交的 lambda_eff 的差距。"""
    m = {k: float(v) for k, v in tg.official(U, w, h).items()}
    m["lambda_eff_vs_ref_pct"] = 100 * (m["lambda_eff"] / LAMBDA_REF - 1)
    m["w_neg_mass"] = float(-w[w < 0].sum())
    m["gates_ok"] = bool(m["error_1"] <= 0.02 and m["E_gap"] > core.E_GAP_FLOOR and m["Lambda"] > 49.0
                         and m["gap_in_domain"])
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--save", action="store_true", help="把 h 寫回 npz（H2_I = -h）")
    ap.add_argument("--margin", type=float, default=1e-6)
    args = ap.parse_args()
    tg = core.Target(device="cpu", dtype=torch.float64)
    for f in args.files:
        U, w, _ = core.load_ckpt(f)
        h = fit_h(tg, U, w, margin=args.margin, log=core.log)
        m = report(tg, U, w, h)
        core.log(f"{f}\n   官方（連續）：" + json.dumps({k: (round(v, 7) if isinstance(v, float) else v) for k, v in m.items()}))
        with (core.OUT / "lamfit.jsonl").open("a") as fh:
            fh.write(json.dumps({"file": f, **m}) + "\n")
        if args.save:
            core.save_ckpt(f, U, w, h, **{k: v for k, v in m.items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
