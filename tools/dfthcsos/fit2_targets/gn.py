"""Gauss-Newton（Levenberg-Marquardt）打磨：用共軛梯度解每一步的線性方程，不存 Jacobian。

為什麼：L-BFGS 在尾段每 500 步只降 1e-4（問題的條件數很差）。這是最小平方問題
  f = || T - X^T X ||_F^2，X = W^T P(U)
Gauss-Newton 的 Hessian 作用在方向 d 上只要一次前向微分（dX）和一次反向微分：
  H d = J_X^T [ 4 X (dX^T X + X^T dX) ]，dX = J_X d
每一步解 (H + lam * D^-1) d = -g（D = bigfit.make_precond 的對角前置條件，同時當 CG 的前置條件與阻尼的尺度），
只在自由變數上解（貼著 w = 0 且梯度朝外的權重先固定），走完再投影回 w >= 0。
lam 依實際下降與預測下降的比值調整（LM 的標準做法）。

用法（從已分組的解接著打磨）：
    .venv/bin/python tools/dfthcsos/fit2_targets/gn.py out/fit2_targets/r9b127c45/ckpt.npz --iters 40 --cg 80
輸出：同資料夾的 ckpt_gn.npz（格式同 ckpt.npz）。GPU 記憶體 < 2 GiB。
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

import bigfit
import core
import gpu_loss

log = core.log


def polish(loss, U, W, keep, iters, cg_iters=80, lam=0.1, tag="GN", save=None, every=5, full=False):
    """U (n, 76)、W (n, K)、keep (n, K) 都是 numpy。回傳 (U, W, error_2)。

    full=True：用完整的 Hessian（前向微分套在梯度上），不是 Gauss-Newton 近似。這個問題的殘差不小，
    小葉子方向上被 Gauss-Newton 丟掉的那一項（-4 dX R）和留下的一樣大，近似會失準。
    完整的 Hessian 可能不是正定：CG 遇到負曲率就加大阻尼重來。
    """
    dev, dt = loss.device, loss.dtype
    n, K = W.shape
    keep_t = torch.tensor(keep, device=dev, dtype=dt)
    V = torch.tensor(U, device=dev, dtype=dt)
    Wt = torch.tensor(W * keep, device=dev, dtype=dt).clamp_min(0)

    def model(V, W):
        Un = V / V.norm(dim=1, keepdim=True)
        return (W * keep_t).T @ loss.sym_outer(Un)

    def value(V, W):
        X = model(V, W)
        R = loss.Ts - X.T @ X
        return float((R * R).sum()), X, R

    f, _, _ = value(V, Wt)
    t0 = time.time()
    for it in range(1, iters + 1):
        Vg = V.clone().requires_grad_(True)
        Wg = Wt.clone().requires_grad_(True)
        X = model(Vg, Wg)
        Xd = X.detach()
        R = loss.Ts - Xd.T @ Xd
        gV, gW = torch.autograd.grad(X, (Vg, Wg), grad_outputs=-4 * Xd @ R, retain_graph=True)
        free = (keep_t > 0) & ~((Wt <= 0) & (gW >= 0))
        gW = gW * free
        D = bigfit.make_precond(loss, V.double(), Wt.double(), keep_t, "diag").to(dt)
        DV, DW = D[:V.numel()].view_as(V), D[V.numel():].view_as(Wt)

        def fscalar(Vx, Wx):
            Xx = model(Vx, Wx)
            Rx = loss.Ts - Xx.T @ Xx
            return (Rx * Rx).sum()

        def hess(dV, dW, lam):
            if full:
                _, (hV, hW) = torch.func.jvp(torch.func.grad(fscalar, argnums=(0, 1)), (V, Wt), (dV, dW))
                return hV + lam * dV / DV, (hW + lam * dW / DW) * free
            _, dX = torch.func.jvp(model, (V, Wt), (dV, dW))
            S = dX.T @ Xd
            hV, hW = torch.autograd.grad(X, (Vg, Wg), grad_outputs=4 * Xd @ (S + S.T), retain_graph=True)
            return hV + lam * dV / DV, (hW + lam * dW / DW) * free

        accepted = False
        for _ in range(6):
            # 前置條件共軛梯度（未知數只在自由變數上）
            dV, dW = torch.zeros_like(V), torch.zeros_like(Wt)
            rV, rW = -gV, -gW
            zV, zW = rV * DV, rW * DW * free
            pV, pW = zV.clone(), zW.clone()
            rz = float((rV * zV).sum() + (rW * zW).sum())
            rz0 = rz
            for _ in range(cg_iters):
                hV, hW = hess(pV, pW, lam)
                curv = float((pV * hV).sum() + (pW * hW).sum())
                if curv <= 0:  # 負曲率（只會在 full 時發生）：這個 lam 不夠大
                    dV, dW = torch.zeros_like(V), torch.zeros_like(Wt)
                    break
                a = rz / curv
                dV += a * pV; dW += a * pW
                rV -= a * hV; rW -= a * hW
                zV, zW = rV * DV, rW * DW * free
                rz_new = float((rV * zV).sum() + (rW * zW).sum())
                if rz_new < 1e-6 * rz0:
                    break
                pV = zV + (rz_new / rz) * pV; pW = zW + (rz_new / rz) * pW
                rz = rz_new
            # 預測下降量（二次模型）：-g.d - 1/2 d.H d，用 CG 的殘差算：1/2 (-g.d + r.d)… 直接用 -1/2 g.d - 1/2 r.d
            pred = 0.5 * float(-(gV * dV).sum() - (gW * dW).sum() + (rV * dV).sum() + (rW * dW).sum())
            if not (dV.any() or dW.any()):
                lam *= 5.0
                continue
            Vn = V + dV
            Vn = Vn / Vn.norm(dim=1, keepdim=True)
            Wn = (Wt + dW).clamp_min(0) * keep_t
            fn, _, _ = value(Vn, Wn)
            ratio = (f - fn) / max(pred, 1e-30)
            if fn < f:
                V, Wt, f, accepted = Vn, Wn, fn, True
                lam = lam * (0.4 if ratio > 0.6 else 1.0 if ratio > 0.25 else 3.0)
                break
            lam *= 5.0
        if it % every == 0 or it == iters or not accepted:
            log(f"   {tag} {it:4d} 步：error_2 = {max(f, 0) ** 0.5:.6f}  lam = {lam:.3g}（{time.time() - t0:.0f} 秒）")
            if save is not None:
                save(V.double().cpu().numpy(), Wt.double().cpu().numpy(), max(f, 0) ** 0.5)
        if not accepted:
            log(f"   {tag} 停：連續 6 次加大阻尼都沒有下降")
            break
    return V.double().cpu().numpy(), Wt.double().cpu().numpy(), max(f, 0) ** 0.5


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--cg", type=int, default=80)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--out", default="ckpt_gn.npz")
    args = ap.parse_args()
    gpu_loss.setup()
    tg = core.load_target()
    loss = gpu_loss.Loss(tg)
    with np.load(args.ckpt) as d:
        Ub, wb = d["U"], np.clip(d["W"], 0, None)
    R, B, C = wb.shape
    n, K = R * B, R * C
    mask = gpu_loss.block_mask(R, B, C).astype(np.float64)
    W0 = np.zeros((n, K))
    for r in range(R):
        W0[r * B:(r + 1) * B, r * C:(r + 1) * C] = wb[r]
    U0 = Ub.reshape(n, -1)
    log(f"({R},{B},{C}) 起點 error_2 = {core.error2(tg, U0, wb):.6f}")

    def save(U, W, e2):
        wblk = np.stack([W[r * B:(r + 1) * B, r * C:(r + 1) * C] for r in range(R)])
        np.savez(args.ckpt.parent / args.out, U=U.reshape(R, B, -1), W=wblk, H2_I=np.zeros((R, C)), e2=e2, shape=np.array([R, B, C]))

    U, W, e2 = polish(loss, U0, W0, mask, args.iters, cg_iters=args.cg, lam=args.lam, save=save)
    wblk = np.stack([W[r * B:(r + 1) * B, r * C:(r + 1) * C] for r in range(R)])
    log(f"完成：fp64 複核 error_2 = {core.error2(tg, U, wblk):.6f}；存檔 {args.ckpt.parent / args.out}")


if __name__ == "__main__":
    main()
