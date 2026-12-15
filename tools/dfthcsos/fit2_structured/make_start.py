"""把本資料夾的起點（df / atom / rand）或存檔轉成 gpu_train.py --start 吃的格式（theta、w、h）。

用來做公平對照：同一個起點，分別交給對照組的 L-BFGS-B（gpu_train.py）與本資料夾的 LM。
用法：.venv/bin/python tools/dfthcsos/fit2_structured/make_start.py --init atom --R 9 --B 127 --C 45 --out x.npz
      .venv/bin/python tools/dfthcsos/fit2_structured/make_start.py --ckpt y.npz --out x.npz
"""

import argparse
from pathlib import Path

import numpy as np

import core
import init


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--init", choices=["df", "rand", "atom"])
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--R", type=int)
    ap.add_argument("--B", type=int)
    ap.add_argument("--C", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import feasibility
    import qat

    tree = feasibility.load_base()[1]  # 只取公開的 Givens 樹（角度的座標系），不取向量或權重
    if args.ckpt:
        U, w, _ = core.load_ckpt(args.ckpt)
    else:
        U, w = init.make(core.load_target(), args.init, args.R, args.B, args.C, args.seed)
    R, B, C = w.shape
    theta = qat.encode(U.reshape(R * B, core.N), tree, 7)
    np.savez(args.out, theta=theta, w=np.clip(w, 0, None), h=np.zeros((R, C)))
    print("wrote", args.out, w.shape)


if __name__ == "__main__":
    main()
