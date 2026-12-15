"""從零開始擬合 error_2（結構化 LM，見 lm.py）。

用法：
    .venv/bin/python tools/dfthcsos/fit2_structured/fit.py --R 9 --B 127 --C 45 --init df --iters 2000 \
        --out out/fit2_structured/s_9_127_45.npz
    加 --start <npz> 接續（npz 內有 U、W、H2_I）。
輸出：npz（U、W、H2_I = 0、history = (秒, error_2)），同名 .jsonl 記每 10 步的 error_2 與秒數。
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import core
import init
from lm import Fitter


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--R", type=int, required=True)
    ap.add_argument("--B", type=int, required=True)
    ap.add_argument("--C", type=int, required=True)
    ap.add_argument("--init", choices=["df", "rand", "atom"], default="df")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=Path)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--cg-iters", type=int, default=60)
    ap.add_argument("--cg-tol", type=float, default=0.1)
    ap.add_argument("--precond", choices=["kron", "diag"], default="kron")
    ap.add_argument("--mu", type=float, help="負權重的懲罰係數（不給 = 硬限制 w >= 0）；0 = 完全不限制正負號")
    ap.add_argument("--lam", type=float, default=1e-2)
    ap.add_argument("--cg-max", type=int, default=1500, help="CG 上限自動調整時的最大值（每輪）")
    ap.add_argument("--cg64", action="store_true", help="CG 也用 fp64（慢約 10 倍，只用來對照）")
    ap.add_argument("--w-only", type=int, default=0, help="開頭先固定向量、只擬權重的步數")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    core.setup_gpu()
    tg = core.load_target()
    if args.start:
        U, w, _ = core.load_ckpt(args.start)
    else:
        U, w = init.make(tg, args.init, args.R, args.B, args.C, args.seed)
    assert w.shape == (args.R, args.B, args.C)
    ft = Fitter(tg, U, w, lam=args.lam, cg_iters=args.cg_iters, cg_tol=args.cg_tol, precond=args.precond, mu=args.mu,
                cg_dtype=torch.float64 if args.cg64 else torch.float32)
    ft.cg_max = args.cg_max
    core.log(f"({args.R},{args.B},{args.C}) 起點 {args.start or args.init}：error_2 = {ft.e2():.6f}")
    if args.w_only:
        ft.freeze_V = True
        ft.run(args.w_only, seconds=args.seconds)
        ft.freeze_V = False
        ft.lam = args.lam
        core.log("只擬權重的階段結束，開始向量與權重一起擬")
    ft.run(args.iters, ckpt=args.out, seconds=args.seconds)
    U, w = ft.state()
    m = core.metrics(tg, U, w)
    core.log(f"完成：error_2 = {m['e2']:.6f}（numpy fp64 複核），混號量 sum s+ s- = {m['mixed']:.4f}，"
             f"重運算 {ft.heavy_count} 次，CG {ft.cg_count} 次")
    with args.out.with_suffix(".jsonl").open("a") as f:
        for sec, e2 in ft.history[::10]:
            f.write(json.dumps({"seconds": round(sec, 1), "e2": e2}) + "\n")


if __name__ == "__main__":
    main()
