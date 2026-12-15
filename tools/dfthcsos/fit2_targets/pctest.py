"""一次性測試：同一個起點（已分組的解），比較 S3 用不同設定時 error_2 降得多快。

用法：.venv/bin/python tools/dfthcsos/fit2_targets/pctest.py out/fit2_targets/r9b127c45/s3.npz 1500 none diag diag64 diag64h100
  none／diag：前置條件；結尾 64 = 函數與梯度用 fp64 算；h100 = L-BFGS 記憶 100 組。
"""
import sys

import numpy as np
import torch

import bigfit
import core
import gpu_loss

gpu_loss.setup()
tg = core.load_target()
with np.load(sys.argv[1]) as d:
    U, W, vlab, klab = d["U"], d["W"], d["vlab"], d["klab"]
mask = (vlab[:, None] == klab[None, :]).astype(np.float64)
for mode in sys.argv[3:]:
    core.log(f"== {mode}")
    hist = 100 if "h100" in mode else 30
    bigfit.PRECOND_U_SCALE = 4.0 if "u4" in mode else 0.25 if "u025" in mode else 1.0
    bigfit.PRECOND_EPS = 0.1 if "e1" in mode else 0.001 if "e001" in mode else 0.01
    loss = gpu_loss.Loss(tg, dtype=torch.float64 if "64" in mode else torch.float32)
    bigfit.descend(loss, U, W * mask, int(sys.argv[2]), chunk=500, keep=mask, tag=mode, history=hist,
                   precond="diag" if mode.startswith("diag") else None)
