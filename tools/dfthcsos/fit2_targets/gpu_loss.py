"""GPU 上的 error_2^2（fp32，直接算殘差）。大組與分組共用同一條路：W 是 (n, K) 的稠密矩陣，分組用遮罩。

  n = R*B 個向量，K = R*C 片葉子；X = W^T P，P = sym(u u^T) (n, 2926)。
  分組結構 = 遮罩 mask[b, k] = 1 當向量 b 與葉子 k 同一組。
"""

import numpy as np
import torch

import core


def setup(mem_gib=3.5):
    """限制這個行程的 GPU 記憶體（GB10 的 CPU、GPU 共用記憶體）。"""
    torch.backends.cuda.matmul.allow_tf32 = False
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, mem_gib * 2**30 / total))


class Loss:
    def __init__(self, tg, dtype=torch.float32, device="cuda"):
        self.Ts = torch.tensor(tg["Ts"], device=device, dtype=dtype)
        self.iu0 = torch.tensor(core.IU[0], device=device)
        self.iu1 = torch.tensor(core.IU[1], device=device)
        self.wgt = torch.tensor(core.WGT, device=device, dtype=dtype)
        self.offsym = tg["offsym"]
        self.dtype, self.device = dtype, device

    def sym_outer(self, U):
        return U[:, self.iu0] * U[:, self.iu1] * self.wgt

    def e2sq(self, V, W):
        """V (n, 76) 不必是單位向量；W (n, K)。"""
        U = V / V.norm(dim=1, keepdim=True)
        X = W.T @ self.sym_outer(U)
        resid = self.Ts - X.T @ X
        return torch.sum(resid * resid) + self.offsym


def block_mask(R, B, C):
    """標準排列的分組遮罩：向量 r*B+b、葉子 r*C+c。"""
    m = np.zeros((R * B, R * C), dtype=bool)
    for r in range(R):
        m[r * B:(r + 1) * B, r * C:(r + 1) * C] = True
    return m


def to_blocks(U, W, vlab, klab, R, B, C):
    """依標籤把大組的 (U, W) 排成 (R,B,76)、(R,B,C)；組外的權重丟掉。"""
    Ub = np.zeros((R, B, U.shape[1])); Wb = np.zeros((R, B, C))
    for r in range(R):
        vi, ki = np.where(vlab == r)[0], np.where(klab == r)[0]
        assert len(vi) == B and len(ki) == C
        Ub[r] = U[vi]
        Wb[r] = W[np.ix_(vi, ki)]
    return Ub, Wb
