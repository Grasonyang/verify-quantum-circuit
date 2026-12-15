"""fit2_targets 的共用工具：目標張量 T、特徵分解（快取）、error_2、公開解、官方複核。

記號：
  T_sym (2926 x 2926)：FCIDUMP 的 (pq|rs) 加 S 位移，寫在對稱矩陣的正交座標（非對角乘 sqrt2）。
  葉子 L_k = sqrt(lam_k) * q_k：T_sym 的第 k 大特徵方向，攤回 76 x 76 對稱矩陣。
  模型 X (R*C, 2926)：第 (r,c) 列 = sum_b w[r,b,c] * sym(u_rb u_rb^T)。
  error_2^2 = || T_sym - X^T X ||_F^2 + offsym（T 不在對稱座標裡的部分，常數）。
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "out" / "fit2_targets"
sys.path.insert(0, str(HERE.parent))

import inputs  # noqa: E402

N = 76
D = N * (N + 1) // 2  # 2926
IU = np.triu_indices(N)
WGT = np.where(IU[0] == IU[1], 1.0, np.sqrt(2.0))
PUBLIC = Path.home() / ".datasets/vqcc-public/ozertuu-quantum-sim-linalg-cache/dfthcsos/submission.npz"


def log(text):
    import time
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def sym_target(ref):
    """T_sym、||T||_F^2、offsym。"""
    T = ref["tei"].reshape(N * N, N * N).astype(np.float64)
    diag = np.arange(N) * (N + 1)
    T[:, diag] += 0.5 * ref["S"].reshape(-1)[:, None]
    T[diag, :] += 0.5 * ref["S"].reshape(-1)[None, :]
    TT = float(np.sum(T * T))
    idx = IU[0] * N + IU[1]
    Ts = T[np.ix_(idx, idx)] * WGT[:, None] * WGT[None, :]
    return Ts, TT, TT - float(np.sum(Ts * Ts))


def load_target(cache=True):
    """回傳 dict：ref、Ts、TT、offsym、lam（由大到小）、Q（欄是特徵向量）。特徵分解存在 out/ 下。"""
    ref = inputs.read_reference()
    Ts, TT, offsym = sym_target(ref)
    path = OUT / "eig.npz"
    if cache and path.exists():
        with np.load(path) as d:
            lam, Q = d["lam"], d["Q"]
    else:
        lam, Q = np.linalg.eigh(Ts)
        lam, Q = lam[::-1].copy(), Q[:, ::-1].copy()
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(path, lam=lam, Q=Q)
    return {"ref": ref, "Ts": Ts, "TT": TT, "offsym": offsym, "lam": lam, "Q": Q}


def sym_outer(U):
    """每列 u → u u^T 的對稱座標 (n, 2926)。"""
    return U[:, IU[0]] * U[:, IU[1]] * WGT


def to_matrix(x):
    """對稱座標 (…, 2926) → 76 x 76 對稱矩陣。"""
    x = np.asarray(x)
    M = np.zeros(x.shape[:-1] + (N, N))
    M[..., IU[0], IU[1]] = x / WGT
    Mt = np.swapaxes(M, -1, -2)
    return M + Mt - M * np.eye(N)


def columns(U, w):
    """X (R*C, 2926)。U (R*B, 76)、w (R, B, C)。"""
    R, B, C = w.shape
    P = sym_outer(U).reshape(R, B, D)
    return np.einsum("rbc,rbk->rck", w, P).reshape(R * C, D)


def error2(tg, U, w):
    """fp64 的 error_2（直接算殘差）。"""
    X = columns(U, w)
    resid = tg["Ts"] - X.T @ X
    return float(np.sqrt(np.sum(resid * resid) + tg["offsym"]))


def load_public():
    """公開解：7 位元 word 解出的向量 U (R*B, 76)、一體向量 V、w、h、樹。只拿來比較，不當起點。"""
    import model
    with np.load(PUBLIC, allow_pickle=False) as d:
        words = np.array(d["angle_words"], dtype=np.int64)
        tree = inputs.check_tree(d["tree_edges"])
        w, h = model.from_native(np.array(d["W"]), np.array(d["H2_I"]))
        Wn, H2 = np.array(d["W"]), np.array(d["H2_I"])
    vec = inputs.decode_vectors(words, tree, 7)
    return {"words": words, "tree": tree, "w": w, "h": h, "V": vec[:N], "U": vec[N:], "W_native": Wn, "H2_I": H2}


def one_body_vectors(ref, U, w, h):
    """h1' 的特徵向量（列）。連續解的一體向量直接取它們，error_1 = 0。"""
    t = w.sum(axis=1) + h
    z = np.einsum("rbc,rc->rb", w, t).reshape(-1)
    h1_thc = ref["oei"] - 0.5 * np.einsum("prrq->pq", ref["tei"])
    H0 = h1_thc - 0.5 * ref["electrons"] * ref["S"] + ref["beta_1"] * np.eye(N)
    _, vec = np.linalg.eigh(H0 + (U.T * z) @ U)
    return vec.T


def official(ref, U, w, h, V=None):
    """官方 dfthc_math.evaluate_dfthc_vectors（連續向量，不量化）。w 可帶正負號；W = -(sum|w| ... ) 見下。

    這裡沿用 repo 的參數化：w_B = -h，官方的 W = w_B - sum_b w。
    """
    from dfthcsos.scoreinfra import dfthc_math, reference
    if V is None:
        V = one_body_vectors(ref, U, w, h)
    W = -(w.sum(axis=1) + h)
    return dfthc_math.evaluate_dfthc_vectors(
        np.concatenate([V, U]), w, W, ref["S"], ref["beta_1"],
        {"oei": ref["oei"], "tei": ref["tei"], "electrons": ref["electrons"], "ecore": ref["ecore"]},
        energy_upper=reference.UPPER_ENERGY)
