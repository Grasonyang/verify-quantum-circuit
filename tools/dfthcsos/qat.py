"""量化感知重訓（issue #10）的核心：向量也能動時，(角度, w, h) → 指標與梯度。

和 model.py 的差別：model.Problem 把向量固定、預先算好 Tp；這裡向量每一步都在變，
所以 error_2 的一次項改用 T 的特徵分解計算，梯度一路傳回 Givens 樹的角度。

記號（同 model.py）：
  u_i：二體向量，由 75 個角度在 Givens 樹上轉出來（官方 reconstruct_u_vectors）。
  角度用「word 單位」的實數 theta 表示：弧度 = pi * theta / 2^(brot-1)，
  四捨五入 theta 就是 loader 要載入的 word。
  x_rc = sum_b w_rbc vec(u_b u_b^T)
  error_2^2 = sum_(rc, r'c') <x_rc, x_r'c'>^2 - 2 sum_rc x_rc^T T x_rc + ||T||^2
  一次項：T 只作用在對稱矩陣上，攤成 2926 維的對稱座標（非對角乘 sqrt2）後做特徵分解
  T_sym = Q diag(lam) Q^T，只留 |lam| > tol 的 K 個（tol = 1e-7 時捨去的部分 < 1e-6）。
  所以 x^T T x = sum_k lam_k (q_k . x)^2，q_k . x_rc = sum_b w_rbc A_bk，A = P Q（P 是對稱座標的 u u^T）。

h1' = H0 + sum_i z_i u_i u_i^T，z = w t、t = s + h（見 model.py），
對 h1' 的梯度 G 傳到 u_i 是 2 z_i G u_i。
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

import model

N = 76


# ---------------------------------------------------------------------------
# Givens 樹：角度 → 向量，以及反向傳梯度
# ---------------------------------------------------------------------------


def decode(theta, tree, brot):
    """theta（word 單位的實數，形狀 (n, N-1)）→ 單位向量 (n, N)。和官方 reconstruct_u_vectors 一樣。"""
    rad = np.pi * theta / (1 << (brot - 1))
    cos, sin = np.cos(rad), np.sin(rad)
    v = np.zeros((theta.shape[0], theta.shape[1] + 1))
    v[:, 0] = 1.0
    for k, (p, c) in enumerate(tree):
        a = v[:, p].copy()
        v[:, p] = cos[:, k] * a  # 子節點一開始是 0，所以只剩這兩項
        v[:, c] = sin[:, k] * a
    return v


def decode_grad(theta, tree, brot, v, gv):
    """反向傳播：對輸出向量的梯度 gv → 對 theta 的梯度。v 是 decode 的輸出。

    從最後一條邊往回走：把旋轉倒回去得到當時的輸入，同時傳梯度。
    """
    scale = np.pi / (1 << (brot - 1))
    rad = scale * theta
    cos, sin = np.cos(rad), np.sin(rad)
    v = v.copy()
    g = gv.copy()
    gtheta = np.empty_like(theta)
    for k in range(len(tree) - 1, -1, -1):
        p, c = tree[k]
        vp, vc = v[:, p], v[:, c]
        gp, gc = g[:, p], g[:, c]
        # 輸出 (p', c') = (cos a, sin a)（輸入的 c 是 0）；d/dtheta = (-c', p')
        gtheta[:, k] = scale * (-gp * vc + gc * vp)
        a = cos[:, k] * vp + sin[:, k] * vc  # 倒回去的輸入
        ga = cos[:, k] * gp + sin[:, k] * gc
        v[:, p], v[:, c] = a, 0.0
        g[:, p], g[:, c] = ga, 0.0
    return gtheta


def encode(U, tree, brot):
    """單位向量 → theta（word 單位，連續）。decode 的反函數（向量的整體正負號不保留）。"""
    v = np.array(U, dtype=np.float64, copy=True)
    theta = np.zeros((v.shape[0], len(tree)))
    for k in range(len(tree) - 1, -1, -1):
        p, c = tree[k]
        rad = np.arctan2(v[:, c], v[:, p])
        theta[:, k] = rad / np.pi * (1 << (brot - 1))
        v[:, p] = np.hypot(v[:, p], v[:, c])
        v[:, c] = 0.0
    return np.mod(theta, 1 << brot)


# ---------------------------------------------------------------------------
# T 的特徵分解（只算一次）
# ---------------------------------------------------------------------------


class Target:
    """error_2 用的 T 在對稱座標裡的特徵分解。Ts 是 (2926, 2926) 的對稱座標矩陣。"""

    def __init__(self, Ts, tol=1e-7, TT=None):
        n = Ts.shape[0]
        size = int(round((np.sqrt(8 * n + 1) - 1) / 2))  # n = size (size + 1) / 2
        self.iu = np.triu_indices(size)
        self.wgt = np.where(self.iu[0] == self.iu[1], 1.0, np.sqrt(2.0))
        self.TT = float(np.sum(Ts * Ts)) if TT is None else TT  # ||T||_F^2（T 對 pq、rs 對稱時兩者相等）
        lam, Q = np.linalg.eigh(Ts)
        keep = np.abs(lam) > tol
        self.lam, self.Q = lam[keep], np.ascontiguousarray(Q[:, keep])
        self.dropped = float(np.sqrt(np.sum(lam[~keep] ** 2)))

    @classmethod
    def from_reference(cls, ref, tol=1e-7):
        """官方 FCIDUMP 的 (pq|rs) 加上 S 的位移項（同 model.Problem）。"""
        T = ref["tei"].reshape(N * N, N * N).astype(np.float64)
        diag = np.arange(N) * (N + 1)
        T[:, diag] += 0.5 * ref["S"].reshape(-1)[:, None]
        T[diag, :] += 0.5 * ref["S"].reshape(-1)[None, :]
        TT = float(np.sum(T * T))
        iu = np.triu_indices(N)
        wgt = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
        idx = iu[0] * N + iu[1]
        Ts = T[np.ix_(idx, idx)] * wgt[:, None] * wgt[None, :]
        del T
        return cls(Ts, tol, TT)

    def sym_outer(self, U):
        """每列 u → u u^T 的對稱座標 (n, 2926)。"""
        return U[:, self.iu[0]] * U[:, self.iu[1]] * self.wgt

    def sym_grad_to_U(self, U, G):
        """對 sym_outer(U) 的梯度 G (n, 2926) → 對 U 的梯度：f = u^T H u，grad = 2 H u。"""
        n = U.shape[0]
        H = np.zeros((n, U.shape[1], U.shape[1]))
        half = G * self.wgt * np.where(self.iu[0] == self.iu[1], 1.0, 0.5)
        H[:, self.iu[0], self.iu[1]] = half
        H[:, self.iu[1], self.iu[0]] += np.where(self.iu[0] == self.iu[1], 0.0, 1.0) * half
        return 2 * np.einsum("npq,nq->np", H, U)


# ---------------------------------------------------------------------------
# 指標與梯度
# ---------------------------------------------------------------------------


def error2(tg, U, w, need_grad=True):
    """error_2^2 與對 U (RB, N)、w (R, B, C) 的梯度。"""
    R, B, C = w.shape
    S = U @ U.T
    M = S * S
    # 二次項 ||Gram||^2，Gram = Wm^T M Wm（Wm 是區塊對角）
    Z = np.concatenate([M[:, r * B:(r + 1) * B] @ w[r] for r in range(R)], axis=1)  # M Wm (RB, RC)
    gram = np.concatenate([w[r].T @ Z[r * B:(r + 1) * B] for r in range(R)], axis=0)  # (RC, RC)
    quad = float(np.sum(gram * gram))
    # 一次項 sum_rc x^T T x：先組出 x_rc（RC 列，比 RB 少），再乘 Q（#44 的加速，結果相同）
    P = tg.sym_outer(U)
    X = np.concatenate([w[r].T @ P[r * B:(r + 1) * B] for r in range(R)])  # (RC, 2926)
    Y = X @ tg.Q  # (RC, K)
    lin = float(np.sum(Y * Y * tg.lam))
    value = quad - 2 * lin + tg.TT
    if not need_grad:
        return value, None, None
    # 對 w 與 P：d lin / d x_rc = 2 Q (lam * y_rc)
    Hx = (Y * tg.lam) @ tg.Q.T  # (RC, 2926)
    gw = np.empty_like(w)
    gP = np.empty_like(P)
    ZG = Z @ gram  # M Wm Gram (RB, RC)
    for r in range(R):
        s, sc = slice(r * B, (r + 1) * B), slice(r * C, (r + 1) * C)
        gw[r] = 4 * ZG[s, sc] - 4 * P[s] @ Hx[sc].T
        gP[s] = -4 * w[r] @ Hx[sc]
    # 對 U：二次項經過 M，d quad / dM = 2 Wm Gram Wm^T
    GM = np.zeros((R * B, R * B))
    for r in range(R):
        sr = slice(r * B, (r + 1) * B)
        WG = w[r] @ gram[r * C:(r + 1) * C]  # (B, RC)
        for q in range(R):
            GM[sr, q * B:(q + 1) * B] = WG[:, q * C:(q + 1) * C] @ w[q].T
    GM *= 2
    gU = 4 * (GM * S) @ U  # dM_ij = 2 S_ij (du_i.u_j + u_i.du_j)，GM 對稱
    gU += tg.sym_grad_to_U(U, gP)
    return value, gU, gw


class Model:
    """固定的部分：H0、const、一體向量 V、T 的分解、形狀。"""

    def __init__(self, ref, target, R, B, C):
        self.R, self.B, self.C = R, B, C
        self.target = target
        h1_thc = ref["oei"] - 0.5 * np.einsum("prrq->pq", ref["tei"])
        self.H0 = h1_thc - 0.5 * ref["electrons"] * ref["S"] + ref["beta_1"] * np.eye(N)
        self.const = model.E_UPPER - ref["ecore"] + ref["electrons"] * ref["beta_1"]

    def error2(self, U, w, need_grad=True):
        return error2(self.target, U, w, need_grad)

    def evaluate(self, U, w, h, V, need_grad=True):
        """全部指標；need_grad 時 grad[名稱] = (gU, gw, gh, gV)。"""
        R, B, C = w.shape
        t = w.sum(axis=1) + h
        z = np.einsum("rbc,rc->rb", w, t).reshape(-1)
        h1 = self.H0 + (U.T * z) @ U
        lam, vec = np.linalg.eigh(h1)
        overlap = np.abs(V @ vec)
        rows, cols = linear_sum_assignment(-overlap)
        matched = np.empty(N)
        matched[rows] = lam[cols]
        D = (V.T * matched) @ V - h1
        e1sq = float(np.sum(D * D))
        pos = float(lam[lam > 0].sum())
        neg = float(-lam[lam < 0].sum())
        t2 = float(np.sum(t * t))
        E_gap = self.const + 2 * neg + 0.5 * t2
        Lambda = pos + neg + 0.25 * t2
        e2sq, gU2, gw2 = self.error2(U, w, need_grad)
        out = {
            "error_1": np.sqrt(e1sq), "error_2": np.sqrt(max(e2sq, 0.0)),
            "pos": pos, "neg": neg, "E_gap": E_gap, "Lambda": Lambda,
            "lambda_eff": float(np.sqrt(max(E_gap * (2 * Lambda - E_gap), 0.0))),
            "e1sq": e1sq, "e2sq": e2sq, "t2": t2,
        }
        if not need_grad:
            return out

        def from_h1(G):
            """對 h1' 的梯度 → (gU, gw, gh)。"""
            GU = U @ G
            gz = np.sum(GU * U, axis=1)
            gU = 2 * z[:, None] * GU
            gzr = gz.reshape(R, B)
            gt = np.einsum("rb,rbc->rc", gzr, w)
            gw = gzr[:, :, None] * t[:, None, :] + gt[:, None, :]
            return gU, gw, gt

        zero_V = np.zeros_like(V)
        g = np.sum((V @ D) * V, axis=1)
        coef = np.zeros(N)
        coef[cols] = g[rows]
        gV1 = 4 * matched[:, None] * (V @ D)  # D 對 V_j 的偏微分
        grads = {
            "e1sq": (*from_h1(2 * ((vec * coef) @ vec.T - D)), gV1),
            "pos": (*from_h1((vec * (lam > 0)) @ vec.T), zero_V),
            "neg": (*from_h1(-(vec * (lam < 0)) @ vec.T), zero_V),
            "e2sq": (gU2, gw2, np.zeros_like(h), zero_V),
            "t2": (np.zeros_like(U), np.broadcast_to(2 * t[:, None, :], w.shape).copy(), 2 * t, zero_V),
        }
        out["grad"] = grads
        return out
