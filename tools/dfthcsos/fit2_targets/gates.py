"""連續解的門檻檢查：向量固定，重擬 (w, h) 讓 lambda_eff 最小，再用官方 evaluate_dfthc_vectors 複核。

限制：error_2 <= 連續最佳 + slack、E_gap > 3.914898；一體向量取 h1' 的特徵向量（連續時 error_1 = 0）。
沿用 repo 的 dfinit.refit（augmented Lagrangian）。CPU，約 1 GB。

用法：.venv/bin/python tools/dfthcsos/fit2_targets/gates.py out/fit2_targets/r9b127c45/ckpt.npz [--slack 2e-4]
輸出：同資料夾的 gated.npz（U、W、H2_I、V1 = 一體向量）與 gates.json。
"""

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import json
from pathlib import Path

import numpy as np

import core

REF_LAMBDA_EFF = 46.8625


def start_h(ref, U, w):
    """h 的起點：h = alpha * s（s = 每欄的權重和），alpha 掃一維，取 E_gap 過門檻且 lambda_eff 最小的。

    只擬 error_2 的解 h = 0，E_gap 通常遠高於下限；從那裡開始 augmented Lagrangian 要很多輪才拉得回來。
    """
    import model
    R, B, C = w.shape
    V = core.one_body_vectors(ref, U, w, np.zeros((R, C)))
    pb = model.Problem(np.concatenate([V, U]), R, B, ref["oei"], ref["tei"], ref["S"], ref["beta_1"], ref["electrons"], ref["ecore"])
    s = w.sum(axis=1)
    best = None
    for alpha in np.linspace(0, 1.5, 151):
        m = model.evaluate(pb, w, alpha * s, with_grad=False)
        ok = m["E_gap"] > 3.914898
        key = (not ok, m["lambda_eff"] if ok else -m["E_gap"])
        if best is None or key < best[0]:
            best = (key, alpha, m)
    _, alpha, m = best
    core.log(f"   h 起點 alpha = {alpha:.2f}：E_gap = {m['E_gap']:.4f}  pos = {m['pos']:.4f}  lambda_eff = {m['lambda_eff']:.4f}")
    return alpha * s


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--slack", type=float, default=2e-4)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--iters", type=int, default=400)
    args = ap.parse_args()
    import dfinit
    tg = core.load_target(); ref = tg["ref"]
    with np.load(args.ckpt) as d:
        Ub, w = d["U"], np.clip(d["W"], 0, None)
    R, B, C = w.shape
    U = Ub.reshape(R * B, -1)
    e2 = core.error2(tg, U, w)
    core.log(f"({R},{B},{C}) 連續 error_2 = {e2:.6f}；refit 限制 error_2 <= {e2 + args.slack:.6f}")
    h0 = start_h(ref, U, w)
    w2, h2 = dfinit.refit(ref, U, w, h0, e2 + args.slack, rounds=args.rounds, iters=args.iters, log=core.log)
    m = core.official(ref, U, w2, h2)
    res = {k: float(m[k]) for k in ("error_1", "error_2", "E_gap", "Lambda", "lambda_eff")}
    res.update(shape=[R, B, C], e2_unconstrained=e2, lambda_eff_vs_ref=res["lambda_eff"] / REF_LAMBDA_EFF - 1,
               gates_ok=bool(res["error_1"] <= 0.02 and res["error_2"] <= 0.02 and res["E_gap"] > 3.914898 and res["Lambda"] > 49.0))
    core.log(json.dumps(res))
    V1 = core.one_body_vectors(ref, U, w2, h2)
    np.savez(args.ckpt.parent / "gated.npz", U=Ub, W=w2, H2_I=-h2, V1=V1, shape=np.array([R, B, C]))
    (args.ckpt.parent / "gates.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
