"""GPU 大鄰域搜尋：在已經全部量化的解上，每輪放開一小批角度（依敏感度加權抽樣），GPU 上連續最佳化，
再分兩段凍結回格點；error_2 變小才收下。輸入、輸出格式同 squant.py 的 *_frozen.npz（只支援無 wire）。

用法：
    .venv/bin/python tools/dfthcsos/e2e/glns.py --frozen out/e2e/L50_w0_frozen.npz --rounds 12 --frac 0.04 \
        --iters 2000 --out out/e2e/L50_w0_lns_frozen.npz
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import feasibility  # noqa: E402
import inputs  # noqa: E402
import squant  # noqa: E402
import tlbfgs  # noqa: E402

log = feasibility.log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--frac", type=float, default=0.04)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    d = dict(np.load(a.frozen))
    brot = int(d.get("brot", 7))
    tree = np.array(d["tree"])
    words, w = np.array(d["theta"]).astype(np.int64), np.array(d["w"])
    ref = inputs.read_reference()
    tr = SimpleNamespace(tree=tree, brot=brot)
    opt = tlbfgs.make_optimizer(ref, tree, a.iters, log=lambda s: None)
    none = np.zeros(words.shape, bool)
    theta = words.astype(float)
    theta, w, best = opt(tr, theta, w, none, 0, 0.05)  # 只擬 w
    log(f"起點（只擬 w）error_2 = {best:.6f}")
    rng = np.random.default_rng(a.seed)
    hist, t0 = [], time.time()
    for r in range(1, a.rounds + 1):
        s = squant.sensitivity(theta, w, tree, brot).ravel()
        k = int(a.frac * s.size)
        pick = rng.choice(s.size, size=k, replace=False, p=s / s.sum())
        free = np.zeros(s.size, bool)
        free[pick] = True
        free = free.reshape(theta.shape)
        th, w1, e_cont = opt(tr, theta, w, free, 0, 0.05)
        # 兩段凍結：敏感的一半先捨入
        sc = np.where(free, squant.sensitivity(th, w1, tree, brot), -np.inf).ravel()
        order = np.argsort(-sc)[: k // 2]
        th = th.copy()
        th.flat[order] = np.round(th.flat[order])
        free2 = free.copy()
        free2.flat[order] = False
        th, w1, _ = opt(tr, th, w1, free2, 0, 0.05)
        th = np.where(free, np.round(th), th)
        th, w1, e_new = opt(tr, th, w1, none, 0, 0.05)
        kept = e_new < best
        if kept:
            theta, w, best = th, w1, e_new
            np.savez(a.out, **dict(d, theta=np.mod(theta, 1 << brot).astype(np.int64), w=w))
        hist.append({"round": r, "e_cont": e_cont, "e_new": e_new, "kept": bool(kept), "best": best})
        log(f"   第 {r} 輪：放開 {k} 個角度，連續 {e_cont:.6f}，凍結回去 {e_new:.6f}，"
            f"{'收下' if kept else '退回'}（最好 {best:.6f}，{time.time() - t0:.0f} 秒）")
    np.savez(a.out, **dict(d, theta=np.mod(theta, 1 << brot).astype(np.int64), w=w, lns=json.dumps(hist)))
    log(f"完成：error_2 {best:.6f}")


if __name__ == "__main__":
    main()
