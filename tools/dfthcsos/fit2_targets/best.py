"""印出幾個 ckpt.npz 裡 error_2 最小的那個路徑（給佇列用）。用法：best.py a/ckpt.npz b/ckpt.npz"""
import sys

import numpy as np

print(min(sys.argv[1:], key=lambda p: float(np.load(p)["e2"])))
