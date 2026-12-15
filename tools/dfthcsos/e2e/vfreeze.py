"""向量層級的逐步凍結（GPU，U 空間的 L-BFGS，用 fit2_structured 的 PQN）。

每階段把「捨入傷害」最大的一批向量整條捨入到格點（75 個角度一起，wire 的奇偶限制用 finish.round_constrained），
從此固定；其餘向量（連續，在 U 空間）與 w 用 PQN 再擬合（凍結的向量梯度歸零，不會動）。
比角度層級的凍結（squant.py + gqat.py，scipy L-BFGS-B）每步快約 3 倍，而且其餘向量完全自由。
捨入傷害 = ||w_a||^2 * ||u_q u_q^T - u u^T||^2。

用法：
    .venv/bin/python tools/dfthcsos/e2e/vfreeze.py --ckpt out/e2e/ckpt_c50.npz --wires 40 --iters 2500 \
        --out out/e2e/v50_w40_frozen.npz
輸出格式同 squant.py 的 *_frozen.npz（theta 整數 word、w、wires、tree、h），接著用
    squant.py --from-frozen ... 做保奇偶的格點座標下降。
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "fit2_structured"))
import core  # noqa: E402
import torch  # noqa: E402
from pqn import PQN  # noqa: E402

import feasibility  # noqa: E402
import finish  # noqa: E402
import inputs  # noqa: E402
import qat  # noqa: E402
import squant  # noqa: E402

N = 76


class MaskedPQN(PQN):
    """凍結的向量梯度歸零。"""

    def fg(self, V, W, dtype=None):
        f, gV, gW = super().fg(V, W, dtype)
        return f, gV * self.vmask, gW


def damage(U, Uq, w):
    R, B, C = w.shape
    U2, Uq2 = U.reshape(R * B, N), Uq.reshape(R * B, N)
    d = (Uq2 @ U2.T).diagonal() ** 2  # (u_q . u)^2
    return np.sum(w**2, axis=2).reshape(-1) * (2 - 2 * d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True, help="連續 checkpoint（U、W、H2_I）")
    ap.add_argument("--h", type=Path, default=None, help="H2_I 的來源（gates.py 輸出）；只存進輸出")
    ap.add_argument("--wires", type=int, default=0)
    ap.add_argument("--fracs", default="0.05,0.15,0.3,0.5,0.75,1.0")
    ap.add_argument("--iters", type=int, default=2500)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    core.setup_gpu()
    tg = core.load_target()
    tree = feasibility.load_base()[1]
    U, w, H2_I = core.load_ckpt(a.ckpt)
    R, B, C = w.shape
    U = U / np.linalg.norm(U, axis=-1, keepdims=True)
    w = np.clip(w, 0, None)
    if a.h:
        with np.load(a.h) as d:
            H2_I = np.array(d["H2_I"])
    # wire 選法同 squant（連續起點的敏感度）
    theta = qat.encode(U.reshape(R * B, N), tree, 7)
    s = squant.sensitivity(theta, w, tree, 7)
    prices = squant.wire_prices(s)
    wires = sorted(prices, key=prices.get)[: a.wires]
    comp, chains = squant.components(wires)
    core.log(f"({R},{B},{C}) 起點 error_2 = {core.metrics(tg, U, w)['e2']:.6f}；wire {len(wires)} 條，鏈 {len(chains)}")
    frozen = np.zeros(R * B, bool)
    words = np.zeros((R * B, N - 1), dtype=np.int64)
    hist, t0 = [], time.time()
    for frac in [float(x) for x in a.fracs.split(",")]:
        theta = qat.encode(U.reshape(R * B, N), tree, 7)
        s = squant.sensitivity(theta, w, tree, 7)
        q = finish.round_constrained(theta, s, comp, chains)
        Uq = qat.decode(q.astype(float), tree, 7)
        dmg = np.where(frozen, -np.inf, damage(U, Uq.reshape(U.shape), w))
        need = int(round(frac * R * B)) - int(frozen.sum())
        pick = np.argsort(-dmg)[:max(need, 0)]
        words[pick] = q[pick]
        frozen[pick] = True
        U = U.reshape(R * B, N).copy()
        U[pick] = Uq[pick]
        U = U.reshape(R, B, N)
        e_round = core.metrics(tg, U, w)["e2"]
        if frozen.all():
            # 全部凍結：只擬 w
            p = MaskedPQN(tg, U, w, precond="none", m=30, log=lambda x: None)
        else:
            p = MaskedPQN(tg, U, w, precond="none", m=30, log=lambda x: None)
        p.compact = True
        p.vmask = torch.tensor((~frozen).astype(np.float64).reshape(R, B, 1), device=p.dev)
        e2 = p.run(a.iters)
        U, w = p.state()
        U = U.reshape(R * B, N)
        U[frozen] = qat.decode(words[frozen].astype(float), tree, 7)  # 保險：凍結的向量完全等於格點
        U = U.reshape(R, B, N)
        e2 = core.metrics(tg, U, w)["e2"]
        hist.append({"frac": frac, "e2_after_round": e_round, "e2": e2, "seconds": round(time.time() - t0)})
        core.log(f"   凍結 {frac:.2f}：捨入後 {e_round:.6f}，再擬合後 {e2:.6f}（{time.time() - t0:.0f} 秒）")
    viol = squant.check_wires(words, wires)
    extra = {"wires": np.array(wires, dtype=np.int64).reshape(-1, 2), "tree": tree,
             "h": np.clip(-H2_I, 0, None)}
    np.savez(a.out, theta=words, w=w, hist=json.dumps(hist), **extra)
    core.log(f"完成：error_2 {hist[-1]['e2']:.6f}，wire 違反 {sum(viol.values())}")


if __name__ == "__main__":
    main()
