"""帶門檻的聯合打磨：向量 U、權重 w、h 一起動，最小化 error_2，同時滿足 E_gap 與 lambda_eff 的限制。

只擬 error_2 的解，h1' 不會剛好接近 0，lambda_eff 會很大（E_gap 拉不到下限）；向量固定的 refit 也救不回來，
所以把門檻放進同一個最佳化（augmented Lagrangian，內層是 pqn 的投影式 L-BFGS）：
  目標   f  = error_2^2 * 1e4
  限制 c1 = 1 - E_gap / (3.914898 + margin) <= 0
       c2 = lambda_eff^2 / L^2 - 1 <= 0，L = 46.8625 * (1 + tol)
  h1' = H0 + sum_rc t_rc X_rc，t = sum_b w + h；pos、neg = h1' 正、負特徵值的絕對值和（fp64、自動微分）
  E_gap = const + 2 neg + sum t^2 / 2，lambda_eff^2 = E_gap * (2 pos - const)
連續解的一體向量取 h1' 的特徵向量，所以 error_1 = 0；Lambda > 49 自動滿足（約 282）。
最後用官方 evaluate_dfthc_vectors 複核。

用法：
    .venv/bin/python tools/dfthcsos/fit2_targets/joint.py out/fit2_targets/r9b127c45/ckpt.npz --rounds 12 --steps 1500
輸出：同資料夾的 gated.npz（U、W、H2_I = -h、V1）與 gates.json。
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import bigfit
import core
import gpu_loss
import pqn

REF = 46.8625
E_GAP_FLOOR = 3.914898
E_UPPER = -22140.27335


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--tol", type=float, default=0.002, help="lambda_eff 允許比 46.8625 高多少（比例）")
    ap.add_argument("--margin", type=float, default=1e-5)
    ap.add_argument("--rho", type=float, default=3.0)
    ap.add_argument("--precond", choices=["none", "diag", "gram"], default="gram")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="gated")
    args = ap.parse_args()
    log = core.log
    dev = args.device
    if dev == "cuda":
        gpu_loss.setup()
    tg = core.load_target(); ref = tg["ref"]
    loss = gpu_loss.Loss(tg, device=dev)
    dt = loss.dtype
    with np.load(args.ckpt) as d:
        Ub, wb = d["U"], np.clip(d["W"], 0, None)
        h_start = -d["H2_I"] if "H2_I" in d else None
    R, B, C = wb.shape
    n, K = R * B, R * C
    U0 = Ub.reshape(n, -1)
    mask = gpu_loss.block_mask(R, B, C)
    W0 = np.zeros((n, K)); 
    for r in range(R):
        W0[r * B:(r + 1) * B, r * C:(r + 1) * C] = wb[r]
    s0 = W0.sum(0)
    h0 = 0.4 * s0 if h_start is None or not np.any(h_start) else np.clip(h_start.ravel(), 0, None)
    h1_thc = ref["oei"] - 0.5 * np.einsum("prrq->pq", ref["tei"])
    H0 = torch.tensor(h1_thc - 0.5 * ref["electrons"] * ref["S"] + ref["beta_1"] * np.eye(core.N), device=dev, dtype=torch.float64)
    const = E_UPPER - ref["ecore"] + ref["electrons"] * ref["beta_1"]
    keep = torch.tensor(mask, device=dev, dtype=torch.float64)
    L2 = (REF * (1 + args.tol)) ** 2
    gap_target = E_GAP_FLOOR + args.margin
    nu = U0.size
    nonneg = torch.ones(nu + n * K + K, dtype=torch.bool, device=dev); nonneg[:nu] = False
    mult = np.zeros(2); rho = args.rho
    info = {}

    def metrics(V, W, h):
        """V、W、h 都是 fp64 張量（可微）。回傳 e2sq（fp32 算）、E_gap、lambda_eff^2、pos、neg。"""
        Wm = W * keep
        e2sq = loss.e2sq(V.to(dt), Wm.to(dt)).double()
        Un = V / V.norm(dim=1, keepdim=True)
        t = Wm.sum(0) + h
        z = Wm @ t
        h1 = H0 + (Un.T * z) @ Un
        lam = torch.linalg.eigvalsh(h1)
        pos, neg = torch.relu(lam).sum(), torch.relu(-lam).sum()
        gap = const + 2 * neg + 0.5 * (t * t).sum()
        return e2sq, gap, gap * (2 * pos - const), pos, neg

    def make_fun(scale):
        def fun(x):
            V = (x[:nu].view(n, -1) * scale).requires_grad_(True)
            W = x[nu:nu + n * K].view(n, K).requires_grad_(True)
            h = x[nu + n * K:].requires_grad_(True)
            e2sq, gap, le2, pos, neg = metrics(V, W, h)
            c = [1 - gap / gap_target, le2 / L2 - 1]
            f = e2sq * 1e4
            for i in range(2):
                f = f + (torch.relu(mult[i] + rho * c[i]) ** 2 - mult[i] ** 2) / (2 * rho)
            f.backward()
            info.update(e2=float(e2sq.detach().clamp_min(0)) ** 0.5, gap=float(gap.detach()), le=float(le2.detach().clamp_min(0)) ** 0.5, pos=float(pos.detach()), neg=float(neg.detach()), c=[float(c[0].detach()), float(c[1].detach())])
            return float(f.detach()), torch.cat([V.grad.ravel() * scale, W.grad.ravel(), h.grad])
        return fun

    xU = torch.tensor(U0, device=dev, dtype=torch.float64)
    xW = torch.tensor(W0, device=dev, dtype=torch.float64)
    xh = torch.tensor(h0, device=dev, dtype=torch.float64)
    _, g = make_fun(1.0)(torch.cat([xU.ravel(), xW.ravel(), xh]))
    scale = float(g[nu:nu + n * K].pow(2).mean().sqrt() / g[:nu].pow(2).mean().sqrt().clamp_min(1e-30))
    if args.precond != "none":
        scale = 1.0
    fun = make_fun(scale)
    log(f"({R},{B},{C}) 起點：error_2 = {info['e2']:.6f}  E_gap = {info['gap']:.4f}  lambda_eff = {info['le']:.4f}  pos = {info['pos']:.4f}")
    t0 = time.time()
    best = None
    for rnd in range(args.rounds):
        x0 = torch.cat([(xU / scale).ravel(), xW.ravel(), xh])
        D = None if args.precond == "none" else bigfit.make_precond(loss, xU, xW, keep, args.precond, extra=K)
        x, _ = pqn.minimize(fun, x0, nonneg, args.steps, precond=D)
        xU = x[:nu].view(n, -1) * scale
        xU = xU / xU.norm(dim=1, keepdim=True)
        xW = x[nu:nu + n * K].view(n, K) * keep
        xh = x[nu + n * K:]
        fun(torch.cat([(xU / scale).ravel(), xW.ravel(), xh]))
        c = np.array(info["c"])
        mult = np.maximum(0, mult + rho * c)
        viol = float(np.max(np.maximum(c, 0)))
        log(f"   第 {rnd + 1:2d} 輪：error_2 = {info['e2']:.6f}  E_gap = {info['gap']:.6f}  lambda_eff = {info['le']:.4f}"
            f"（比 {REF} {100 * (info['le'] / REF - 1):+.3f}%） pos = {info['pos']:.4f}  違反 {viol:.2e}  rho = {rho:g}（{time.time() - t0:.0f} 秒）")
        if viol > 1e-4:
            rho *= 3
        Un, Wn, hn = xU.cpu().numpy(), xW.cpu().numpy(), xh.cpu().numpy()
        wblk = np.stack([Wn[r * B:(r + 1) * B, r * C:(r + 1) * C] for r in range(R)])
        np.savez(args.ckpt.parent / f"{args.out}_last.npz", U=Un.reshape(R, B, -1), W=wblk, H2_I=-hn.reshape(R, C), shape=np.array([R, B, C]))
    # 官方複核（fp64、官方函式）；E_gap 差一點點沒過時，把 h 整體微調
    hblk = hn.reshape(R, C)
    m = core.official(ref, Un, wblk, hblk)
    res = {k: float(m[k]) for k in ("error_1", "error_2", "E_gap", "Lambda", "lambda_eff")}
    res.update(shape=[R, B, C], lambda_eff_vs_ref=res["lambda_eff"] / REF - 1,
               gates_ok=bool(res["error_1"] <= 0.02 and res["error_2"] <= 0.02 and res["E_gap"] > E_GAP_FLOOR and res["Lambda"] > 49.0))
    log("官方（連續）：" + json.dumps(res))
    V1 = core.one_body_vectors(ref, Un, wblk, hblk)
    np.savez(args.ckpt.parent / f"{args.out}.npz", U=Un.reshape(R, B, -1), W=wblk, H2_I=-hblk, V1=V1, shape=np.array([R, B, C]))
    (args.ckpt.parent / f"{args.out}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
