"""從零開始擬合 error_2：GPU 上的預條件投影 L-BFGS（見 pqn.py）。

用法：
    .venv/bin/python tools/dfthcsos/fit2_structured/fit_pqn.py --R 9 --B 127 --C 45 --init atom --seconds 1800 \\
        --out out/fit2_structured/q_9_127_45.npz
    加 --start <npz> 接續；--precond none 是不用 Kronecker 預條件的一般 L-BFGS（對照）。
輸出：npz（U、W、H2_I = 0、history = (秒, error_2)），同名 .jsonl 每 50 步一筆。
"""

import argparse
import json
from pathlib import Path

import numpy as np

import core
import init
from pqn import PQN


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--R", type=int, required=True)
    ap.add_argument("--B", type=int, required=True)
    ap.add_argument("--C", type=int, required=True)
    ap.add_argument("--init", choices=["df", "rand", "atom"], default="atom")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-global", type=int, default=1, help="atom 起點的全域組數")
    ap.add_argument("--start", type=Path)
    ap.add_argument("--iters", type=int, default=10**9)
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--m", type=int, default=30, help="L-BFGS 記憶組數")
    ap.add_argument("--precond", choices=["kron", "none"], default="kron")
    ap.add_argument("--refresh", type=int, default=100, help="每幾步重算一次預條件")
    ap.add_argument("--loop", action="store_true", help="precond none 時用逐對的兩段遞迴（舊寫法，慢，對照用）")
    ap.add_argument("--fp64", action="store_true", help="函數與梯度一開始就用 fp64（慢約 10 倍）")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    core.setup_gpu()
    tg = core.load_target()
    if args.start:
        U, w, _ = core.load_ckpt(args.start)
    elif args.init == "atom":
        U, w = init.atom_init(tg, args.R, args.B, args.C, np.random.default_rng(args.seed), n_global=args.n_global)
    else:
        U, w = init.make(tg, args.init, args.R, args.B, args.C, args.seed)
    assert w.shape == (args.R, args.B, args.C)
    q = PQN(tg, U, w, m=args.m, precond=args.precond, refresh=args.refresh)
    q.compact = not args.loop
    if args.fp64:
        import torch

        q.eval_dtype = torch.float64
    core.log(f"({args.R},{args.B},{args.C}) 起點 {args.start or args.init}：error_2 = {q.e2_64():.6f}")
    e2 = q.run(args.iters, ckpt=args.out, seconds=args.seconds)
    U, w = q.state()
    m = core.metrics(tg, U, w)
    core.log(f"完成：error_2 = {m['e2']:.6f}（numpy fp64 複核；GPU fp64 {e2:.6f}），函數 {q.evals} 次")
    with args.out.with_suffix(".jsonl").open("a") as f:
        for sec, e in q.history[::50]:
            f.write(json.dumps({"seconds": round(sec, 1), "e2": e}) + "\n")


if __name__ == "__main__":
    main()
