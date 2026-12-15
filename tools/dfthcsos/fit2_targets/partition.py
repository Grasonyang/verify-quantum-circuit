"""把大組的權重矩陣 W (n, K) 切成 R 個 (B, C) 的區塊：平衡的雙分群（向量與葉子一起分）。

目標：組內權重總和最大（組外的之後要歸零）。做法：
  起點：W 正規化後做 SVD，取前 R 個奇異向量當座標，k-means 再平衡。
  改善：固定葉子標籤 → 向量用指派問題分到各組（每組剛好 B 個）；固定向量標籤 → 葉子同理；交替到不動。
"""

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.optimize import linear_sum_assignment


def balanced_assign(score, size):
    """score (m, R)：每個物件放到各組的得分；每組剛好 size 個，總得分最大。"""
    m, R = score.shape
    assert m == R * size
    cost = -np.repeat(score, size, axis=1)  # 每組展開成 size 個位置
    rows, cols = linear_sum_assignment(cost)
    lab = np.empty(m, dtype=int)
    lab[rows] = cols // size
    return lab


def inblock(M, vlab, klab):
    return float(M[vlab[:, None] == klab[None, :]].sum() / M.sum())


def refine(M, vlab, klab, R, B, C, rounds=20):
    for _ in range(rounds):
        onek = np.eye(R)[klab]  # (K, R)
        new_v = balanced_assign(M @ onek, B)
        onev = np.eye(R)[new_v]
        new_k = balanced_assign(M.T @ onev, C)
        if np.array_equal(new_v, vlab) and np.array_equal(new_k, klab):
            break
        vlab, klab = new_v, new_k
    return vlab, klab


def cocluster(M, R, B, C, restarts=8, seed=0, init=None):
    """回傳 (vlab, klab, 組內比例)。init = (vlab, klab) 時只從它改善（退火時沿用上一輪的分法）。"""
    M = np.asarray(M, dtype=np.float64)
    if init is not None:
        vlab, klab = refine(M, init[0], init[1], R, B, C)
        return vlab, klab, inblock(M, vlab, klab)
    rng = np.random.default_rng(seed)
    d1, d2 = M.sum(1) + 1e-12, M.sum(0) + 1e-12
    A = M / np.sqrt(d1)[:, None] / np.sqrt(d2)[None, :]
    Uu, s, Vt = np.linalg.svd(A, full_matrices=False)
    emb = np.concatenate([Uu[:, 1:R + 1] / np.sqrt(d1)[:, None], Vt[1:R + 1].T / np.sqrt(d2)[:, None]])
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    n = M.shape[0]
    best = None
    for t in range(restarts):
        cen, _ = kmeans2(emb, R, minit="++", seed=int(rng.integers(1 << 30)))
        dist = ((emb[:, None, :] - cen[None]) ** 2).sum(-1)
        vlab = balanced_assign(-dist[:n], B)
        klab = balanced_assign(-dist[n:], C)
        vlab, klab = refine(M, vlab, klab, R, B, C)
        f = inblock(M, vlab, klab)
        if best is None or f > best[2]:
            best = (vlab, klab, f)
    return best


# ---------------------------------------------------------------------------
# 允許向量重複使用的分法：只把葉子分成 R 組，每組各自挑用量最大的 B 個向量（不同組可以挑到同一個）
# ---------------------------------------------------------------------------


def top_sets(M, klab, R, B):
    """sets (n, R)：第 r 組用量（組內葉子的權重和）最大的 B 個向量。"""
    use = np.stack([M[:, klab == r].sum(1) for r in range(R)], axis=1)
    sets = np.zeros(use.shape, dtype=bool)
    for r in range(R):
        sets[np.argsort(-use[:, r], kind="stable")[:B], r] = True
    return sets


def coverage(M, klab, sets):
    return float((M * sets[:, klab]).sum() / M.sum())


def leaf_cluster(M, R, B, C, init=None, rounds=30, seed=0):
    """回傳 (klab, sets, 涵蓋比例)。交替：固定葉子分組 → 每組挑向量；固定向量集合 → 葉子平衡指派到涵蓋最多的組。"""
    M = np.asarray(M, dtype=np.float64)
    if init is None:
        _, klab, _ = cocluster(M, R, M.shape[0] // R, C, seed=seed) if M.shape[0] % R == 0 else (None, None, None)
        if klab is None:  # n 不是 R 的倍數：只用葉子的譜座標分群
            d2 = M.sum(0) + 1e-12
            _, _, Vt = np.linalg.svd(M / np.sqrt(M.sum(1) + 1e-12)[:, None] / np.sqrt(d2)[None, :], full_matrices=False)
            emb = Vt[1:R + 1].T / np.sqrt(d2)[:, None]
            emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
            cen, _ = kmeans2(emb, R, minit="++", seed=seed)
            klab = balanced_assign(-((emb[:, None, :] - cen[None]) ** 2).sum(-1), C)
    else:
        klab = init
    for _ in range(rounds):
        sets = top_sets(M, klab, R, B)
        new = balanced_assign(M.T @ sets, C)
        if np.array_equal(new, klab):
            break
        klab = new
    sets = top_sets(M, klab, R, B)
    return klab, sets, coverage(M, klab, sets)
