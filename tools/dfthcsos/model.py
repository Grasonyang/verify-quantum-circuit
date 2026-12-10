"""dfthcsos 的數學模型：向量固定時，權重 (w, h) → error_1、error_2、Lambda、E_gap、lambda_eff 與梯度。

背景（官方 verify.py 的 evaluate_words 與 scoreinfra/dfthc_math.py）：
  - loader 載入的 angle word 在 Givens 樹上解成單位向量：
    前 N 列是一體向量 v_j，後 R*B 列是二體向量 u_(r,b)。
  - 提交的權重只有 w（npz 的 "W"，形狀 (R, B, C)）與 w_B（npz 的 "H2_I"，形狀 (R, C)）。
    官方的 W = w_B - sum_b w。

這裡的參數化（作者自己的選擇，不是官方的）：
  - 每一欄 (r, c) 的 w 可以整欄變號而指標不變，所以取 w >= 0。
  - W = -(s + h)，s = sum_b w，h >= 0。於是 w_B = -h <= 0，
    Lambda 的二體項 1/4 * sum (sum_b |w| + |w_B|)^2 剛好等於 1/4 * sum (s + h)^2，
    沒有絕對值的折角，L-BFGS-B 的上下界就能處理。

由此推得（t = s + h = -W）：
  h1' = H0 + sum_i z_i u_i u_i^T，z_(r,b) = sum_c w_(r,b,c) * t_(r,c)
  E_gap      = const + 2 * neg + 1/2 * sum t^2
  Lambda     = pos + neg + 1/4 * sum t^2
  lambda_eff = sqrt(E_gap * (2 * Lambda - E_gap)) = sqrt(E_gap * (2 * pos - const))
  pos、neg 是 h1' 正、負特徵值的絕對值總和，const = E_upper - ecore + eta * beta_1。
所以在 E_gap 貼住下限時，要壓低的是 h1' 的正特徵值總和 pos。

error_2 只和 w 有關。展開成小矩陣（i、j 走遍 R*B 個二體向量）：
  error_2^2 = ||Gram||_F^2 - 2 * sum_r <w_r, Tp_rr w_r> + ||T||_F^2
  Gram = Wm^T M Wm，M_ij = (u_i . u_j)^2，Tp_ij = <u_i u_i^T, T u_j u_j^T>
  T 是 FCIDUMP 的 (pq|rs) 加上 S 的位移項。和官方逐項算的結果差 1e-12 以內。
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

E_UPPER = -22140.27335  # 官方 reference.UPPER_ENERGY


class Problem:
    """向量固定後，所有和權重無關的常數（只算一次）。"""

    def __init__(self, vectors, R, B, oei, tei, S, beta_1, electrons, ecore):
        N = oei.shape[0]
        self.N, self.R, self.B = N, R, B
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        self.V = vectors[:N]  # 一體向量 (N, N)
        self.U = vectors[N:]  # 二體向量 (R*B, N)，順序 (r, b)

        # h1' 的常數部分 H0 = H1_THC - eta/2 * S + beta_1 * I
        h1_thc = oei - 0.5 * np.einsum("prrq->pq", tei)
        self.H0 = h1_thc - 0.5 * electrons * S + beta_1 * np.eye(N)
        self.const = E_UPPER - ecore + electrons * beta_1

        # T = (pq|rs) + 1/2 (S_pq d_rs + d_pq S_rs)，攤成 (N^2, N^2) 的矩陣
        T = tei.reshape(N * N, N * N).copy()
        diag = np.arange(N) * (N + 1)
        T[:, diag] += 0.5 * S.reshape(-1)[:, None]
        T[diag, :] += 0.5 * S.reshape(-1)[None, :]
        self.TT = float(np.sum(T * T))
        P = np.einsum("ip,iq->ipq", self.U, self.U).reshape(R * B, N * N)
        TP = T @ P.T  # (N^2, R*B)
        del T
        self.Tp = np.stack([P[r * B:(r + 1) * B] @ TP[:, r * B:(r + 1) * B] for r in range(R)])
        self.M = (self.U @ self.U.T) ** 2


def error2(pb, w):
    """error_2 的平方與它對 w 的梯度。"""
    R, B, C = w.shape
    # Wm 是區塊對角矩陣（第 r 塊是 w_r），只算非零的區塊，比整塊相乘快好幾倍
    Z = np.concatenate([pb.M[:, r * B:(r + 1) * B] @ w[r] for r in range(R)], axis=1)  # M Wm
    gram = np.concatenate([w[r].T @ Z[r * B:(r + 1) * B] for r in range(R)], axis=0)  # Wm^T M Wm
    linear = 0.0
    grad = np.empty_like(w)
    for r in range(R):
        Tw = pb.Tp[r] @ w[r]
        linear += np.sum(w[r] * Tw)
        ZG = Z[r * B:(r + 1) * B] @ gram[:, r * C:(r + 1) * C]  # (M Wm Gram) 的第 r 塊
        grad[r] = 4 * (ZG - Tw)
    value = np.sum(gram * gram) - 2 * linear + pb.TT
    return value, grad


def evaluate(pb, w, h, with_grad=True):
    """所有指標；with_grad 時也回傳各指標對 (w, h) 的梯度。

    回傳 dict：error_1、error_2、pos、neg、E_gap、Lambda、lambda_eff，
    以及 grad[名稱] = (對 w 的梯度, 對 h 的梯度)，名稱為 e1sq、e2sq、pos、neg、t2（= sum t^2）。
    """
    N = pb.N
    t = w.sum(axis=1) + h  # (R, C)，等於 -W
    z = np.einsum("rbc,rc->rb", w, t).reshape(-1)
    h1 = pb.H0 + (pb.U.T * z) @ pb.U
    lam, vec = np.linalg.eigh(h1)

    # error_1：一體向量配對到 h1' 的特徵向量（官方用 |overlap| 的一對一配對）
    overlap = np.abs(pb.V @ vec)
    rows, cols = linear_sum_assignment(-overlap)
    matched = np.empty(N)
    matched[rows] = lam[cols]
    D = (pb.V.T * matched) @ pb.V - h1
    e1sq = float(np.sum(D * D))

    pos = float(lam[lam > 0].sum())
    neg = float(-lam[lam < 0].sum())
    t2 = float(np.sum(t * t))
    E_gap = pb.const + 2 * neg + 0.5 * t2
    Lambda = pos + neg + 0.25 * t2
    e2sq, e2_grad_w = error2(pb, w) if with_grad else (error2(pb, w)[0], None)
    out = {
        "error_1": np.sqrt(e1sq),
        "error_2": np.sqrt(max(e2sq, 0.0)),
        "pos": pos,
        "neg": neg,
        "E_gap": E_gap,
        "Lambda": Lambda,
        "lambda_eff": float(np.sqrt(E_gap * (2 * Lambda - E_gap))),
        "e1sq": e1sq,
        "e2sq": e2sq,
        "t2": t2,
    }
    if not with_grad:
        return out

    def from_h1(G):
        """對 h1' 的梯度 G → 對 (w, h) 的梯度（經過 z 與 t）。"""
        gz = np.sum((pb.U @ G) * pb.U, axis=1).reshape(w.shape[:2])  # u_i^T G u_i
        gt = np.einsum("rb,rbc->rc", gz, w)  # 經過 t 的那一項
        return gz[:, :, None] * t[:, None, :] + gt[:, None, :], gt

    # d(lambda_k) = e_k^T d(h1') e_k，所以 error_1^2 對 h1' 的梯度如下
    g = np.sum((pb.V @ D) * pb.V, axis=1)  # v_j^T D v_j
    coef = np.zeros(N)
    coef[cols] = g[rows]
    grads = {
        "e1sq": from_h1(2 * ((vec * coef) @ vec.T - D)),
        "pos": from_h1((vec * (lam > 0)) @ vec.T),
        "neg": from_h1(-(vec * (lam < 0)) @ vec.T),
        "e2sq": (e2_grad_w, np.zeros_like(h)),
        # sum t^2：t 對每個 w_(r,b,c) 與 h_(r,c) 的偏微分都是 1
        "t2": (np.broadcast_to(2 * t[:, None, :], w.shape).copy(), 2 * t),
    }
    out["grad"] = grads
    return out


def to_native(w, h):
    """(w, h) → npz 要的 "W"（= w）與 "H2_I"（= w_B = -h）。"""
    return w.copy(), -h.copy()


def from_native(w_npz, H2_I):
    """npz 的 (W, H2_I) → (w >= 0, h >= 0)：每欄依 sum_b w 的正負整欄變號，負的小項截成 0。"""
    sign = np.sign(w_npz.sum(axis=1))
    sign[sign == 0] = 1
    w = np.clip(w_npz * sign[:, None, :], 0, None)
    h = np.clip(-H2_I * sign, 0, None)
    return w, h
