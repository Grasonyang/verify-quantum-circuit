"""fit2_structured 的共用核心：目標張量、error_2、其他門檻指標、官方複核、存檔。

模型（官方 dfthc_math.evaluate_dfthc_vectors）：
  X_rc = sum_b w_rbc u_rb u_rb^T（u 是單位向量），
  error_2 = || sum_rc X_rc (x) X_rc - T ||_F，T = (pq|rs) + (S (x) I + I (x) S) / 2。
把對稱矩陣攤成 2926 維的對稱座標（非對角乘 sqrt2）後：
  P_r：(B, 2926)，第 b 列是 sym(u_rb u_rb^T)；X = blockdiag(w_r^T) P，形狀 (R*C, 2926)
  error_2^2 = || Ts - X^T X ||_F^2 + offsym（offsym 是 T 不在對稱座標裡的常數，實際上約 0）
殘差對 X 是二次、X 對 w 是一次、對 u 是二次，所以整個是「結構化的非線性最小平方」。

其他門檻（連續解時一體向量取 h1' 的特徵向量，error_1 = 0）：
  W_rc = H2_I_rc - sum_b w_rbc，h1' = H0 - sum_rc W_rc X_rc
  E_gap = const + 2 neg + 1/2 sum W^2，Lambda = pos + neg + 1/4 sum (sum_b |w| + |H2_I|)^2
  lambda_eff = sqrt(E_gap (2 Lambda - E_gap))
"""

import os
import sys
import time
from pathlib import Path

# 機器上同時有很多工作：BLAS 執行緒開太多會互相空轉，固定 4 條
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import inputs  # noqa: E402

N = 76
NS = N * (N + 1) // 2  # 2926
OUT = HERE.parents[2] / "out" / "fit2_structured"
E_UPPER = -22140.27335
EGAP_FLOOR = 3.914898
LAMBDA_EFF_PUBLIC = 46.8625
PUBLIC = Path.home() / ".datasets/vqcc-public/ozertuu-quantum-sim-linalg-cache/dfthcsos/submission.npz"


def log(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def setup_gpu(limit_gib=3.5):
    """GB10 的安全規則：每個程序的 GPU 記憶體上限（預設 3.5 GiB）。"""
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, limit_gib * 2**30 / total))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load_target():
    """回傳 dict：ref（官方輸入）、Ts (2926, 2926)、TT、offsym、H0、const。第一次算完會存快取。"""
    cache = OUT / "target_cache.npz"
    ref = inputs.read_reference()
    if cache.exists():
        with np.load(cache) as d:
            Ts, TT = d["Ts"], float(d["TT"])
    else:
        T = ref["tei"].reshape(N * N, N * N).astype(np.float64)
        diag = np.arange(N) * (N + 1)
        T[:, diag] += 0.5 * ref["S"].reshape(-1)[:, None]
        T[diag, :] += 0.5 * ref["S"].reshape(-1)[None, :]
        TT = float(np.sum(T * T))
        iu = np.triu_indices(N)
        wgt = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
        idx = iu[0] * N + iu[1]
        Ts = T[np.ix_(idx, idx)] * wgt[:, None] * wgt[None, :]
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(cache, Ts=Ts, TT=TT)
    h1_thc = ref["oei"] - 0.5 * np.einsum("prrq->pq", ref["tei"])
    H0 = h1_thc - 0.5 * ref["electrons"] * ref["S"] + ref["beta_1"] * np.eye(N)
    const = E_UPPER - ref["ecore"] + ref["electrons"] * ref["beta_1"]
    return {"ref": ref, "Ts": Ts, "TT": TT, "offsym": TT - float(np.sum(Ts * Ts)), "H0": H0, "const": const}


class Sym:
    """對稱座標的索引（放在指定裝置上）。"""

    def __init__(self, device="cuda", dtype=torch.float64):
        iu = np.triu_indices(N)
        self.i0 = torch.tensor(iu[0], device=device)
        self.i1 = torch.tensor(iu[1], device=device)
        self.wgt = torch.tensor(np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0)), device=device, dtype=dtype)

    def outer(self, U):
        """每列 u → sym(u u^T)，形狀 (..., 2926)。"""
        return U[..., self.i0] * U[..., self.i1] * self.wgt


def error2sq_torch(Ts, sym, U, w, offsym=0.0):
    """error_2^2。U：(R, B, 76) 單位向量，w：(R, B, C)。"""
    R, B, C = w.shape
    X = torch.einsum("rbc,rbk->rck", w, sym.outer(U)).reshape(R * C, NS)
    resid = Ts - X.T @ X
    return torch.sum(resid * resid) + offsym


def metrics(tg, U, w, H2_I=None):
    """numpy fp64 的所有指標（連續解：error_1 = 0）。U (R,B,76)，w (R,B,C)，H2_I (R,C) 預設 0。

    回傳 dict：e2、pos、neg、E_gap、Lambda、lambda_eff、t2、mixed（混號懲罰 sum s+ s-）。
    """
    R, B, C = w.shape
    U = U / np.linalg.norm(U, axis=-1, keepdims=True)
    if H2_I is None:
        H2_I = np.zeros((R, C))
    iu = np.triu_indices(N)
    wgt = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    P = U[..., iu[0]] * U[..., iu[1]] * wgt
    X = np.einsum("rbc,rbk->rck", w, P).reshape(R * C, NS)
    resid = tg["Ts"] - X.T @ X
    e2 = float(np.sqrt(np.sum(resid * resid) + tg["offsym"]))
    Wc = H2_I - w.sum(axis=1)
    z = np.einsum("rbc,rc->rb", w, -Wc)
    h1 = tg["H0"] + np.einsum("rb,rbp,rbq->pq", z, U, U)
    lam = np.linalg.eigvalsh(h1)
    pos, neg = float(lam[lam > 0].sum()), float(-lam[lam < 0].sum())
    t2 = float(np.sum(Wc * Wc))
    E_gap = tg["const"] + 2 * neg + 0.5 * t2
    l1 = np.abs(w).sum(axis=1) + np.abs(H2_I)
    Lambda = pos + neg + 0.25 * float(np.sum(l1 * l1))
    sp, sm = np.clip(w, 0, None).sum(axis=1), np.clip(-w, 0, None).sum(axis=1)
    rad = E_gap * (2 * Lambda - E_gap)
    return {"e2": e2, "pos": pos, "neg": neg, "E_gap": E_gap, "Lambda": Lambda, "t2": t2,
            "lambda_eff": float(np.sqrt(rad)) if rad > 0 else float("nan"), "mixed": float(np.sum(sp * sm))}


def one_body_vectors(tg, U, w, H2_I):
    """h1' 的特徵向量（列）：連續解的一體向量，error_1 = 0。"""
    Wc = H2_I - w.sum(axis=1)
    z = np.einsum("rbc,rc->rb", w, -Wc)
    h1 = tg["H0"] + np.einsum("rb,rbp,rbq->pq", z, U, U)
    return np.linalg.eigh(h1)[1].T


def official(tg, U, w, H2_I, V1=None):
    """官方 dfthc_math.evaluate_dfthc_vectors（不量化）。V1：一體向量（預設取 h1' 的特徵向量）。"""
    from dfthcsos.scoreinfra import dfthc_math, reference

    R, B, C = w.shape
    ref = tg["ref"]
    U = U / np.linalg.norm(U, axis=-1, keepdims=True)
    if V1 is None:
        V1 = one_body_vectors(tg, U, w, H2_I)
    Wc = H2_I - w.sum(axis=1)
    return dfthc_math.evaluate_dfthc_vectors(
        np.concatenate([V1, U.reshape(R * B, N)]), w, Wc, ref["S"], ref["beta_1"],
        {"oei": ref["oei"], "tei": ref["tei"], "electrons": ref["electrons"], "ecore": ref["ecore"]},
        energy_upper=reference.UPPER_ENERGY)


def save_ckpt(path, U, w, H2_I=None, **extra):
    """存檔：U (R,B,76)、W (= w，R,B,C)、H2_I (R,C)，和提交 npz 同名同義。"""
    R, B, C = w.shape
    if H2_I is None:
        H2_I = np.zeros((R, C))
    path = Path(path)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, U=U, W=w, H2_I=H2_I, **extra)
    tmp.replace(path)


def load_ckpt(path):
    with np.load(path) as d:
        return d["U"], d["W"], d["H2_I"]


def load_public():
    """公開分解（只當對照，不當起點）：回傳 U (R,B,76)、w、H2_I、一體向量 V1、words、tree。"""
    from dfthcsos.scoreinfra import dfthc_math

    with np.load(PUBLIC, allow_pickle=False) as d:
        words = np.array(d["angle_words"], dtype=np.int64)
        tree = np.array(d["tree_edges"])
        w, H2_I = np.array(d["W"], dtype=np.float64), np.array(d["H2_I"], dtype=np.float64)
    R, B, C = w.shape
    vec = dfthc_math.reconstruct_u_vectors(words / 64.0, tree)
    return vec[N:].reshape(R, B, N), w, H2_I, vec[:N], words, tree
