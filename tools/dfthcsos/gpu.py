"""化學題的 GPU 版 error_2（torch，自動微分）。

和 qat.py 算同一個量，但寫法改成「直接算殘差」，適合 GPU：
  T_sym：FCIDUMP 的兩體張量（加上 S 的位移）攤成 2926 維的對稱座標矩陣（非對角乘 sqrt2，同 qat.Target）。
  x_rc = sum_b w_rbc * sym(u_b u_b^T)          （每一欄 (r, c) 一個 2926 維向量）
  error_2^2 = || T_sym - sum_rc x_rc x_rc^T ||_F^2

qat.py 用「二次項 - 2 一次項 + ||T||^2」的展開式，三項都約 148，相減後只剩 4e-4，
在 fp32 會被捨入誤差吃掉；直接算殘差就沒有這個問題，所以 GPU 上可以用 fp32 訓練，
最後再用 fp64 和官方函式複核。

角度 → 向量用 Givens 樹（和官方 reconstruct_u_vectors 一樣），整段可以自動微分，
所以「角度、權重一起訓練」只要寫 loss 就好。
"""

import numpy as np
import torch

N = 76


def sym_target(ref):
    """T_sym (2926, 2926) 與 ||T||_F^2，數值和 qat.Target.from_reference 用的一樣。"""
    T = ref["tei"].reshape(N * N, N * N).astype(np.float64)
    diag = np.arange(N) * (N + 1)
    T[:, diag] += 0.5 * ref["S"].reshape(-1)[:, None]
    T[diag, :] += 0.5 * ref["S"].reshape(-1)[None, :]
    TT = float(np.sum(T * T))
    iu = np.triu_indices(N)
    wgt = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    idx = iu[0] * N + iu[1]
    Ts = T[np.ix_(idx, idx)] * wgt[:, None] * wgt[None, :]
    return Ts, TT


class Problem:
    """放在 GPU 上的固定資料：T_sym、對稱座標的索引、Givens 樹。"""

    def __init__(self, ref, tree, device="cuda", dtype=torch.float32):
        Ts, TT = sym_target(ref)
        self.device, self.dtype = device, dtype
        self.Ts = torch.tensor(Ts, device=device, dtype=dtype)
        self.TT = TT
        # T 在對稱座標以外的部分（反對稱部分）完全不能被 u u^T 表示，error_2^2 的常數下限
        self.offsym = TT - float(np.sum(Ts * Ts))
        iu = np.triu_indices(N)
        self.iu0 = torch.tensor(iu[0], device=device)
        self.iu1 = torch.tensor(iu[1], device=device)
        self.wgt = torch.tensor(np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0)), device=device, dtype=dtype)
        self.tree = [(int(p), int(c)) for p, c in tree]

    def decode(self, theta, brot):
        """theta（word 單位的實數，(n, 75)）→ 單位向量 (n, 76)。可微分。"""
        rad = theta * (np.pi / (1 << (brot - 1)))
        cos, sin = torch.cos(rad), torch.sin(rad)
        cols = [None] * N
        cols[0] = torch.ones(theta.shape[0], device=theta.device, dtype=theta.dtype)
        for k, (p, c) in enumerate(self.tree):
            a = cols[p]
            cols[p] = cos[:, k] * a
            cols[c] = sin[:, k] * a
        return torch.stack(cols, dim=1)

    def sym_outer(self, U):
        """每列 u → u u^T 的對稱座標 (n, 2926)。"""
        return U[:, self.iu0] * U[:, self.iu1] * self.wgt

    def columns(self, U, w):
        """x_rc：U 是 (R*B, 76)，w 是 (R, B, C) → (R*C, 2926)。"""
        R, B, C = w.shape
        P = self.sym_outer(U).reshape(R, B, -1)
        return torch.einsum("rbc,rbk->rck", w, P).reshape(R * C, -1)

    def error2sq(self, U, w):
        """error_2^2（含 T 反對稱部分的常數）。"""
        X = self.columns(U, w)
        resid = self.Ts - X.T @ X
        return torch.sum(resid * resid) + self.offsym
