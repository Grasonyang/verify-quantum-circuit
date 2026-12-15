"""過完備再剪枝：先用大 B（190 / 254）擬合，再逐輪剪回目標 B，每輪之間用 PQN 重擬合。

剪掉 (r, b) 的代價有封閉式（不重擬合時 error_2^2 的增量，精確值，不是一階近似）：
  X' = X - a p^T（a 是第 r 組的 w_rb·，p = sym(u u^T)，|p| = 1），z = X^T a，alpha = |a|^2
  增量 = 4 z^T Rm p - 2 alpha p^T Rm p + 2 |z|^2 + 2 (z.p)^2 - 4 alpha (z.p) + alpha^2
  Rm = Ts - X^T X。一次 (2926 x 2926) x (2926 x R*B) 的乘法就算完全部候選。
每組 B 必須一樣大，所以每輪每組剪同樣個數（各組挑代價最小的）。

用法：
    .venv/bin/python tools/dfthcsos/fit2_structured/prune.py --R 9 --B0 254 --B 127 --C 45 \\
        --fit-seconds 600 --frac 0.15 --refit-steps 300 --polish-seconds 1200 --tag p254
    加 --start <npz>（大 B 的檔）可跳過第一段。
輸出：out/fit2_structured/<tag>_big.npz（第一段）、<tag>_B<b>.npz（每輪）、<tag>_final.npz、<tag>.jsonl（曲線）。
"""

import argparse
import json
import time

import numpy as np
import torch

import core
import init
from pqn import PQN


def removal_cost(tg_Ts, sym, V, W):
    """每個 (r, b) 剪掉時 error_2^2 的增量（fp64，GPU）。回傳 (R, B) 張量。"""
    U = V / V.norm(dim=-1, keepdim=True)
    R, B, C = W.shape
    P = sym.outer(U)  # (R, B, NS)
    X = torch.bmm(W.transpose(1, 2), P).reshape(R * C, core.NS)
    Rm = tg_Ts - X.T @ X
    Pf = P.reshape(R * B, core.NS)
    # z_rb = sum_c w_rbc X_rc
    Z = torch.bmm(W, X.reshape(R, C, core.NS)).reshape(R * B, core.NS)
    alpha = (W * W).sum(-1).reshape(-1)
    RP = Pf @ Rm  # (RB, NS)，Rm 對稱
    zRp = (Z * RP).sum(-1)
    pRp = (Pf * RP).sum(-1)
    zz = (Z * Z).sum(-1)
    zp = (Z * Pf).sum(-1)
    cost = 4 * zRp - 2 * alpha * pRp + 2 * zz + 2 * zp * zp - 4 * alpha * zp + alpha * alpha
    return cost.reshape(R, B)


def fit(tg, V, W, steps=None, seconds=None, label="", every=1000):
    if torch.is_tensor(V):
        V, W = V.cpu().numpy(), W.cpu().numpy()
    q = PQN(tg, V, W, m=50, precond="none")
    q.log = lambda s: core.log(f"[{label}] {s}") if label else None
    e2 = q.run(steps or 10**9, seconds=seconds, every=every, check=10**9)
    return q.V.clone(), q.W.clone(), e2


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--R", type=int, default=9)
    ap.add_argument("--B0", type=int, default=254)
    ap.add_argument("--B", type=int, default=127)
    ap.add_argument("--C", type=int, default=45)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-global", type=int, default=1)
    ap.add_argument("--start", help="大 B 的 npz（跳過第一段）")
    ap.add_argument("--fit-seconds", type=float, default=600)
    ap.add_argument("--frac", type=float, default=0.15, help="每輪剪掉多出部分的比例（至少 1 個/組）")
    ap.add_argument("--refit-steps", type=int, default=300)
    ap.add_argument("--polish-seconds", type=float, default=1200)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    core.setup_gpu()
    tg = core.load_target()
    out = core.OUT
    curve = (out / f"{args.tag}.jsonl").open("a")
    t0 = time.time()

    def rec(stage, B, e2):
        curve.write(json.dumps({"t": round(time.time() - t0, 1), "stage": stage, "B": B, "e2": e2}) + "\n")
        curve.flush()

    if args.start:
        U, w, _ = core.load_ckpt(args.start)
        V = torch.tensor(U, device="cuda", dtype=torch.float64)
        W = torch.tensor(w, device="cuda", dtype=torch.float64)
        core.log(f"起點 {args.start}：B = {w.shape[1]}")
    else:
        U, w = init.atom_init(tg, args.R, args.B0, args.C, np.random.default_rng(args.seed), n_global=args.n_global)
        core.log(f"第一段：atom 起點 B = {args.B0}，PQN {args.fit_seconds:.0f} 秒")
        V, W, e2 = fit(tg, U, w, seconds=args.fit_seconds, label=f"big{args.B0}")
        core.log(f"第一段完成：B = {args.B0} error_2 = {e2:.6f}")
        rec("big", args.B0, e2)
        U_, w_ = (V / V.norm(dim=-1, keepdim=True)).cpu().numpy(), W.cpu().numpy()
        core.save_ckpt(out / f"{args.tag}_big.npz", U_, w_)

    sym64 = core.Sym("cuda", torch.float64)
    Ts = torch.tensor(tg["Ts"], device="cuda", dtype=torch.float64)
    R = W.shape[0]
    while W.shape[1] > args.B:
        Bc = W.shape[1]
        k = max(1, int(round(args.frac * (Bc - args.B))))
        k = min(k, Bc - args.B)
        cost = removal_cost(Ts, sym64, V, W)
        keep = torch.argsort(cost, dim=1, descending=True)[:, : Bc - k].sort(dim=1).values
        idx = keep.unsqueeze(-1)
        V = torch.gather(V, 1, idx.expand(-1, -1, V.shape[-1]))
        W = torch.gather(W, 1, idx.expand(-1, -1, W.shape[-1]))
        e_cut = float(cost.gather(1, torch.argsort(cost, dim=1)[:, :k]).sum())
        steps = args.refit_steps if W.shape[1] > args.B else args.refit_steps * 3
        V, W, e2 = fit(tg, V, W, steps=steps, label="")
        core.log(f"剪枝 B {Bc} -> {W.shape[1]}（每組剪 {k}，未重擬合增量合計 {e_cut:.2e}）：重擬合 {steps} 步後 error_2 = {e2:.6f}")
        rec("prune", W.shape[1], e2)
        if W.shape[1] % 10 == 7 or W.shape[1] == args.B:
            core.save_ckpt(out / f"{args.tag}_B{W.shape[1]}.npz",
                           (V / V.norm(dim=-1, keepdim=True)).cpu().numpy(), W.cpu().numpy())
    del Ts
    core.log(f"剪到 B = {args.B}，最後 PQN {args.polish_seconds:.0f} 秒")
    q = PQN(tg, V.cpu().numpy(), W.cpu().numpy(), m=50, precond="none")
    e2 = q.run(10**9, ckpt=out / f"{args.tag}_final.npz", seconds=args.polish_seconds, every=500, check=2000)
    Uf, wf = q.state()
    m = core.metrics(tg, Uf, wf)
    core.log(f"完成：({R},{args.B},{args.C}) error_2 = {m['e2']:.6f}（numpy fp64 複核）")
    rec("final", args.B, m["e2"])
    with (out / f"{args.tag}_final_hist.jsonl").open("w") as f:
        for sec, e in q.history[::50]:
            f.write(json.dumps({"seconds": round(sec, 1), "e2": e}) + "\n")


if __name__ == "__main__":
    main()
