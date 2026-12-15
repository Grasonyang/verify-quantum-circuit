"""一次性測試：在 CPU 上跑幾步 Gauss-Newton（gn.py），看每一步能降多少。用法：gntest.py s3.npz 步數 CG次數 [lam]"""
import sys

import numpy as np

import core
import gn
import gpu_loss

tg = core.load_target(); loss = gpu_loss.Loss(tg, device=sys.argv[5] if len(sys.argv) > 5 else "cpu")
d = np.load(sys.argv[1]); U, W, vlab, klab = d["U"], d["W"], d["vlab"], d["klab"]
mask = (vlab[:, None] == klab[None, :]).astype(np.float64)
gn.polish(loss, U, W, mask, int(sys.argv[2]), cg_iters=int(sys.argv[3]), lam=float(sys.argv[4]) if len(sys.argv) > 4 else 0.1, every=1, full=len(sys.argv) > 6)
