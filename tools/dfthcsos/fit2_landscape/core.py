"""fit2_landscape 共用核心：目標張量、可批次的 error_2、lambda 相關指標、官方複核。

記號（同 tools/dfthcsos/model.py）：
  U (R, B, 76)：二體單位向量；w (R, B, C) >= 0；h (R, C) >= 0（npz 的 H2_I = -h）。
  x_rc = sum_b w_rbc * sym(u_rb u_rb^T)（2926 維對稱座標），error_2^2 = ||T_sym - sum x x^T||^2 + offsym。
所有張量函式都接受最前面多一個「批次」維度（K 個起點一起算）。
"""

import os
import sys
import time
from pathlib import Path

# 機器上同時有別的工作：BLAS 固定單執行緒（多執行緒在滿載的機器上做小矩陣反而慢上百倍）
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = REPO / "out" / "fit2_landscape"
sys.path.insert(0, str(HERE.parent))
import inputs  # noqa: E402

N = 76
D = N * (N + 1) // 2  # 2926
E_UPPER = -22140.27335
E_GAP_FLOOR = 3.914898
PUBLIC = Path.home() / ".datasets/vqcc-public/ozertuu-quantum-sim-linalg-cache/dfthcsos/submission.npz"


def log(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def limit_gpu(gib=3.5):
    """GB10 安全：這個 process 的 GPU 記憶體上限（預設 3.5 GiB，規定是 4 GiB）。"""
    total = torch.cuda.mem_get_info()[1]
    torch.cuda.set_per_process_memory_fraction(min(1.0, gib * 2**30 / total))
    torch.backends.cuda.matmul.allow_tf32 = False  # TF32 尾數太短，殘差會被吃掉
    torch.backends.cudnn.allow_tf32 = False


class Target:
    """固定資料：T_sym、它的特徵分解（快取）、一體部分 H0 與常數。"""

    def __init__(self, device="cuda", dtype=torch.float32, need_eig=False):
        self.device, self.dtype = device, dtype
        self._ref = None
        cache = OUT / "cache_target.npz"
        if cache.exists():
            with np.load(cache) as d:
                Ts, self.H0_np = d["Ts"], d["H0"]
                self.TT, self.offsym, self.const = float(d["TT"]), float(d["offsym"]), float(d["const"])
        else:
            ref = self.ref
            T = ref["tei"].reshape(N * N, N * N).astype(np.float64)
            diag = np.arange(N) * (N + 1)
            T[:, diag] += 0.5 * ref["S"].reshape(-1)[:, None]
            T[diag, :] += 0.5 * ref["S"].reshape(-1)[None, :]
            self.TT = float(np.sum(T * T))
            iu = np.triu_indices(N)
            wgt = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
            idx = iu[0] * N + iu[1]
            Ts = T[np.ix_(idx, idx)] * wgt[:, None] * wgt[None, :]
            self.offsym = self.TT - float(np.sum(Ts * Ts))
            h1_thc = ref["oei"] - 0.5 * np.einsum("prrq->pq", ref["tei"])
            self.H0_np = h1_thc - 0.5 * ref["electrons"] * ref["S"] + ref["beta_1"] * np.eye(N)
            self.const = E_UPPER - ref["ecore"] + ref["electrons"] * ref["beta_1"]
            OUT.mkdir(parents=True, exist_ok=True)
            np.savez(cache, Ts=Ts, H0=self.H0_np, TT=self.TT, offsym=self.offsym, const=self.const)
        iu = np.triu_indices(N)
        wgt = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
        self.Ts_np = Ts
        self.iu = iu
        self.wgt_np = wgt
        self.Ts = torch.tensor(Ts, device=device, dtype=dtype)
        self.iu0 = torch.tensor(iu[0], device=device)
        self.iu1 = torch.tensor(iu[1], device=device)
        self.wgt = torch.tensor(wgt, device=device, dtype=dtype)
        self.H0 = torch.tensor(self.H0_np, device=device, dtype=torch.float64)
        if need_eig:
            self.lam, self.Q = self.eig()

    @property
    def ref(self):
        """官方輸入（FCIDUMP 等），要用到才讀（讀一次約 10～20 秒）。"""
        if self._ref is None:
            self._ref = inputs.read_reference()
        return self._ref

    def eig(self):
        """T_sym 的特徵分解（由大到小），快取在 out/。"""
        cache = OUT / "cache_eig.npz"
        if cache.exists():
            with np.load(cache) as d:
                return d["lam"], d["Q"]
        lam, Q = np.linalg.eigh(self.Ts_np)
        lam, Q = lam[::-1].copy(), Q[:, ::-1].copy()
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(cache, lam=lam, Q=Q)
        return lam, Q

    def to(self, dtype):
        """換精度（最後 float64 收尾用），共用 numpy 資料。"""
        other = object.__new__(Target)
        other.__dict__.update(self.__dict__)
        other.dtype = dtype
        other.Ts = torch.tensor(self.Ts_np, device=self.device, dtype=dtype)
        other.wgt = torch.tensor(self.wgt_np, device=self.device, dtype=dtype)
        return other

    # ---- error_2 ----
    def sym_outer(self, U):
        """u → u u^T 的對稱座標，(..., 76) → (..., 2926)。"""
        return U[..., self.iu0] * U[..., self.iu1] * self.wgt

    def columns(self, U, w):
        """x_rc：U (..., R, B, 76)、w (..., R, B, C) → (..., R*C, 2926)。

        用矩陣乘法算 X_rc = U^T diag(w_c) U 再取上三角（比先做 u u^T 的索引快，反向也快）。
        """
        R, B, C = w.shape[-3:]
        lead = w.shape[:-3]
        Uw = (w.transpose(-1, -2).unsqueeze(-1) * U.unsqueeze(-3)).transpose(-1, -2)  # (..., R, C, 76, B)
        Xm = (Uw.reshape(*lead, R, C * N, B) @ U).reshape(*lead, R, C, N, N)  # 每群一次大矩陣乘法
        return self.to_sym(Xm).reshape(*lead, -1, D)

    def to_sym(self, M):
        """對稱矩陣 (..., 76, 76) → 對稱座標 (..., 2926)。"""
        flat = getattr(self, "_flat", None)
        if flat is None:
            flat = self._flat = self.iu0 * N + self.iu1
        return M.reshape(*M.shape[:-2], N * N).index_select(-1, flat) * self.wgt.to(M.dtype)

    def grad_mat(self, G):
        """對稱座標上的梯度 G (..., 2926) → 對稱矩陣 Gsym (..., 76, 76)，使得
        dL/dw_bc = 1/2 u_b^T Gsym_c u_b、dL/du_b = sum_c w_bc Gsym_c u_b。"""
        M = torch.zeros(*G.shape[:-1], N * N, device=G.device, dtype=G.dtype)
        M.index_copy_(-1, self._flat, G * self.wgt.to(G.dtype))
        M = M.reshape(*G.shape[:-1], N, N)
        return M + M.transpose(-1, -2)

    def lowrank(self, k):
        """T_sym 的前 k 個特徵對（GPU）：X @ T ≈ (X Qk) (Lam Qk^T)，k = 600 時誤差 5e-4。"""
        lam, Q = self.eig()
        Qk = torch.tensor(Q[:, :k], device=self.device, dtype=self.dtype)
        QL = (Qk * torch.tensor(lam[:k], device=self.device, dtype=self.dtype)).T.contiguous()
        return Qk, QL

    def e2sq_from_X(self, X):
        resid = self.Ts - X.transpose(-1, -2) @ X
        return (resid * resid).sum(dim=(-1, -2)) + self.offsym

    def e2sq(self, U, w):
        """error_2^2，每個批次一個值。"""
        return self.e2sq_from_X(self.columns(U, w))

    def mat(self, x):
        """對稱座標 (..., 2926) → 對稱矩陣 (..., 76, 76)。"""
        M = torch.zeros(*x.shape[:-1], N, N, device=x.device, dtype=x.dtype)
        v = x / self.wgt.to(x.dtype)
        M[..., self.iu0, self.iu1] = v
        Mt = M.transpose(-1, -2)
        return M + Mt - torch.diag_embed(torch.diagonal(M, dim1=-2, dim2=-1))

    # ---- lambda 相關（float64，可微分）----
    def lam_terms(self, U, w, h=None):
        """h1' = H0 + sum_rc t_rc X_rc 的 pos、neg，t2、E_gap、lambda_eff（一體向量取 h1' 特徵向量，error_1 = 0）。

        這裡 t_rc = sum_b |w_rbc| + h_rc，所以 w 有負值時也和官方的 Lambda 一致
        （官方：w_B = W + sum w，Lambda_2 = 1/4 sum (sum|w| + |w_B|)^2；我們交 W = -(sum w + h)，w_B = -h）。
        """
        U, w = U.double(), w.double()
        s = w.sum(dim=-2)  # (..., R, C)
        h = torch.zeros_like(s) if h is None else h.double()
        Wn = -(s + h)  # 官方的 W_rho_c
        z = -torch.einsum("...rbc,...rc->...rb", w, Wn)  # h1' = H0 - sum W X
        h1 = self.H0 + torch.einsum("...rb,...rbp,...rbq->...pq", z, U, U)
        ev = torch.linalg.eigvalsh(h1.cpu()).to(h1.device)  # 76x76 的特徵分解在 CPU 上比 GPU 快得多
        pos = ev.clamp_min(0).sum(-1)
        neg = (-ev).clamp_min(0).sum(-1)
        t2 = ((w.abs().sum(dim=-2) + h.abs()) ** 2).sum(dim=(-1, -2))
        W2 = (Wn**2).sum(dim=(-1, -2))
        E_gap = self.const + 2 * neg + 0.5 * W2
        Lambda = pos + neg + 0.25 * t2
        lam_eff = torch.sqrt((E_gap * (2 * Lambda - E_gap)).clamp_min(1e-12))
        return {"pos": pos, "neg": neg, "t2": t2, "E_gap": E_gap, "Lambda": Lambda, "lambda_eff": lam_eff}

    # ---- 官方複核 ----
    def official(self, U, w, h=None):
        """官方 dfthc_math.evaluate_dfthc_vectors（連續、不量化），一體向量取 h1' 的特徵向量。

        U (R, B, 76)、w (R, B, C)、h (R, C) 都是 numpy。
        """
        from dfthcsos.scoreinfra import dfthc_math, reference

        ref = self.ref
        R, B, C = w.shape
        h = np.zeros((R, C)) if h is None else h
        Wn = -(w.sum(axis=1) + h)
        z = -np.einsum("rbc,rc->rb", w, Wn).reshape(-1)
        U2 = U.reshape(R * B, N)
        _, vec = np.linalg.eigh(self.H0_np + (U2.T * z) @ U2)
        return dfthc_math.evaluate_dfthc_vectors(
            np.concatenate([vec.T, U2]), w, Wn, ref["S"], ref["beta_1"],
            {"oei": ref["oei"], "tei": ref["tei"], "electrons": ref["electrons"], "ecore": ref["ecore"]},
            energy_upper=reference.UPPER_ENERGY)


def load_public():
    """公開分解（只當對照，不當起點）：U (9,127,76)、w、h、tree、words。

    每欄依 sum_b w 的正負整欄變號（指標不變）；不截斷，公開解有約 0.5% 的極小負值（> -6e-5）。
    """
    with np.load(PUBLIC, allow_pickle=False) as d:
        words = np.array(d["angle_words"], dtype=np.int64)
        tree = inputs.check_tree(d["tree_edges"])
        Wnat, H2 = np.array(d["W"]), np.array(d["H2_I"])
    sign = np.sign(Wnat.sum(axis=1))
    sign[sign == 0] = 1
    w, h = Wnat * sign[:, None, :], -H2 * sign
    vec = inputs.decode_vectors(words, tree, 7)
    R, B, C = w.shape
    return {"U": vec[N:].reshape(R, B, N), "V1": vec[:N], "w": w, "h": h, "tree": tree, "words": words}


def save_ckpt(path, U, w, h=None, **extra):
    """存檔：U（單位向量）、W（= w）、H2_I（= -h），和 submission.npz 同名同義。"""
    U, w = np.asarray(U, dtype=np.float64), np.asarray(w, dtype=np.float64)
    h = np.zeros((w.shape[0], w.shape[2])) if h is None else np.asarray(h, dtype=np.float64)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, U=U, W=w, H2_I=-h, **extra)
    tmp.replace(path)


def load_ckpt(path):
    with np.load(path) as d:
        return d["U"], d["W"], -d["H2_I"]
