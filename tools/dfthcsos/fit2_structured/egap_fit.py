"""接續擬合時把其他門檻一起顧：目標 = error_2^2 + mu (max(0, lambda_eff - L_tgt)^2 + 100 max(0, E_min - E_gap)^2)，H2_I 固定，向量和權重一起動。

為什麼：gates.py 只調 w、H2_I（向量固定）。主線的解只調 h 時 E_gap 最小是 4.079，下限 3.9149；
要把 E_gap 壓到下限就得改 w，代價是 error_2 上升，餘裕小時 lambda_eff 會超過 0.3%。
這裡讓向量一起跟著調，再交給 gates.py 收尾。
E_gap = const + 2 neg(h1') + 1/2 sum_rc t_rc^2，t = sum_b w - H2_I，h1' = H0 + sum_rb (w_rb . t_r) u_rb u_rb^T（同 core.metrics）。

用法：
    .venv/bin/python tools/dfthcsos/fit2_structured/egap_fit.py --start out/fit2_structured/q7_gated2.npz \\
        --mus 1e-4,1e-3 --steps 1500 --device cpu --out out/fit2_structured/e7.npz
"""

import argparse
import json

import numpy as np
import torch

import core
from pqn import PQN


class EgapPQN(PQN):
    """H2_I 固定；懲罰 lambda_eff 超過 l_tgt、E_gap 低於 e_min（兩個都是二次懲罰）。"""

    def __init__(self, tg, U, W, H2_I, mu, l_tgt, e_min, **kw):
        super().__init__(tg, U, W, **kw)
        self.mu, self.l_tgt, self.e_min = mu, l_tgt, e_min
        self.H0 = torch.tensor(tg["H0"], device=self.dev, dtype=torch.float64)
        self.H2 = torch.tensor(H2_I, device=self.dev, dtype=torch.float64)
        self.const = float(tg["const"])

    def gates(self, V, W):
        U = V / V.norm(dim=-1, keepdim=True)
        t = W.sum(1) - self.H2
        z = torch.einsum("rbc,rc->rb", W, t)
        h1 = self.H0 + torch.einsum("rb,rbp,rbq->pq", z, U, U)
        lam = torch.linalg.eigvalsh(h1)
        neg = -lam.clamp_max(0).sum()
        pos = lam.clamp_min(0).sum()
        E = self.const + 2 * neg + 0.5 * (t * t).sum()
        l1 = W.abs().sum(1) + self.H2.abs()
        Lam = pos + neg + 0.25 * (l1 * l1).sum()
        return E, torch.sqrt(E * (2 * Lam - E))

    def fg(self, V, W, dtype=None):
        f, gV, gW = super().fg(V, W, dtype)
        with torch.enable_grad():
            Vg = V.detach().double().requires_grad_(True)
            Wg = W.detach().double().requires_grad_(True)
            E, L = self.gates(Vg, Wg)
            a, b = torch.relu(L - self.l_tgt), torch.relu(self.e_min - E)
            pen = self.mu * (a * a + 100 * b * b)
            if pen.item() > 0:
                pV, pW = torch.autograd.grad(pen, (Vg, Wg))
                gV, gW = gV + pV, gW + pW
        return f + pen.item(), gV, gW


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--start", required=True)
    ap.add_argument("--mus", default="1e-3,1e-2,1e-1")
    ap.add_argument("--l-tgt", type=float, default=core.LAMBDA_EFF_PUBLIC * 1.0015)
    ap.add_argument("--e-min", type=float, default=core.EGAP_FLOOR + 0.0005)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.device == "cuda":
        core.setup_gpu()
    else:
        torch.set_num_threads(5)
    tg = core.load_target()
    U, w, H2 = core.load_ckpt(args.start)
    m = core.metrics(tg, U, w, H2)
    core.log(f"起點 {args.start}：error_2 = {m['e2']:.6f}  E_gap = {m['E_gap']:.5f}  lambda_eff = {m['lambda_eff']:.4f}")
    for mu in (float(x) for x in args.mus.split(",")):
        q = EgapPQN(tg, U, w, H2, mu, args.l_tgt, args.e_min, device=args.device, m=50, precond="none")
        q.log = lambda s: None
        q.run(args.steps, every=10**9, check=10**9)
        U, w = q.state()
        m = core.metrics(tg, U, w, H2)
        core.log(f"mu = {mu:g}：error_2 = {m['e2']:.6f}  E_gap = {m['E_gap']:.5f}  "
                 f"Lambda = {m['Lambda']:.3f}  lambda_eff = {m['lambda_eff']:.4f}")
        core.save_ckpt(args.out, U, w, H2)
    off = core.official(tg, U, w, H2)
    res = {k: float(off[k]) for k in ("error_1", "error_2", "E_gap", "Lambda", "lambda_eff")}
    res["lambda_eff_vs_public_pct"] = 100 * (res["lambda_eff"] / core.LAMBDA_EFF_PUBLIC - 1)
    core.log("官方（連續）：" + json.dumps(res))
    with open(str(args.out).replace(".npz", ".json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
