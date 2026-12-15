"""起點（都不使用公開表的向量或權重）。

  random：亂數單位向量 + 小的正權重。
  local ：局域向量（e_p、(e_p ± e_q)/sqrt2），p、q 依 T 的對角 (pq|pq) 的大小抽樣；公開解的向量平均只落在約 3 個軌域上。
  df    ：T 的特徵分解的葉子輪流分給各群，每群從葉子的特徵向量挑 B 個（同 dfinit.py，#44 的起點）。
  chol  ：T 的 pivoted Cholesky 葉子（比特徵葉子局域）依序分群，其餘同 df。
"""

import core  # 一定要最先 import：它在 numpy 載入前把 BLAS 設成單執行緒
import numpy as np


N, D = core.N, core.D


def rescale(tg, U, w, frac=0.5):
    """整體縮放 w，讓 sum ||x_rc||^2 = frac * tr(T_sym)（X^T X 與 T 同量級）。"""
    import torch

    X = tg.columns(torch.tensor(U, device=tg.device, dtype=tg.dtype), torch.tensor(w, device=tg.device, dtype=tg.dtype))
    cur = float((X * X).sum())
    return w * np.sqrt(frac * float(np.trace(tg.Ts_np)) / cur)


def random_init(tg, R, B, C, seed=0, frac=0.5):
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((R, B, N))
    U /= np.linalg.norm(U, axis=-1, keepdims=True)
    w = np.abs(rng.standard_normal((R, B, C)))
    return U, rescale(tg, U, w, frac)


def local_init(tg, R, B, C, seed=0, frac=0.5, diag_frac=0.3, noise=0.05):
    """局域起點：每群 diag_frac*B 個 e_p，其餘是 (e_p ± e_q)/sqrt2，(p,q) 依 (pq|pq) 抽樣。"""
    rng = np.random.default_rng(seed)
    iu = tg.iu
    d = np.clip(np.diag(tg.Ts_np), 0, None)  # 對稱座標的對角：(pp|pp) 或 2 (pq|pq)
    off = iu[0] != iu[1]
    prob = d[off] / d[off].sum()
    pairs = np.stack([iu[0][off], iu[1][off]], axis=1)
    U = np.zeros((R, B, N))
    nd = int(round(diag_frac * B))
    for r in range(R):
        ps = rng.choice(N, size=nd, replace=nd > N)
        U[r, np.arange(nd), ps] = 1.0
        pick = rng.choice(len(pairs), size=B - nd, replace=False, p=prob)
        sgn = rng.choice([-1.0, 1.0], size=B - nd)
        U[r, np.arange(nd, B), pairs[pick, 0]] = 1.0
        U[r, np.arange(nd, B), pairs[pick, 1]] = sgn
    U += noise * rng.standard_normal(U.shape)
    U /= np.linalg.norm(U, axis=-1, keepdims=True)
    w = np.abs(rng.standard_normal((R, B, C)))
    return U, rescale(tg, U, w, frac)


def leaf_matrices(tg, vecs):
    """對稱座標的列向量 (k, 2926) → 對稱矩陣 (k, 76, 76)。"""
    M = np.zeros((vecs.shape[0], N, N))
    M[:, tg.iu[0], tg.iu[1]] = vecs / tg.wgt_np
    return M + M.transpose(0, 2, 1) - np.einsum("kii->ki", M)[:, :, None] * np.eye(N)


def pivoted_cholesky(A, k, with_pivots=False):
    """PSD 矩陣的 pivoted Cholesky，回傳 L (k, n)：A ≈ L^T L。with_pivots 時也回傳每片的 pivot 索引。"""
    d = np.diag(A).copy()
    L = np.zeros((k, A.shape[0]))
    piv = []
    for i in range(k):
        j = int(np.argmax(d))
        if d[j] <= 1e-14:
            L = L[:i]
            break
        row = (A[j] - L[:i].T @ L[:i, j]) / np.sqrt(d[j])
        L[i] = row
        d -= row * row
        piv.append(j)
    return (L, piv) if with_pivots else L


def regional_groups(tg, piv, R, C, seed=0):
    """Cholesky 葉子依 pivot 軌域對所在的空間區域分群（R-1 個區域群 + 1 個全域群，各 C 片）。

    pivot (p, q) 歸到 p、q 所在的區域裡還沒滿的那一個；都滿了就放全域群；全域群也滿了再放最空的群。
    """
    J, _ = coulomb_exchange(tg)
    lab = regions(J, R - 1, seed)
    groups = [[] for _ in range(R)]
    for k, j in enumerate(piv):
        p, q = int(tg.iu[0][j]), int(tg.iu[1][j])
        cands = sorted({int(lab[p]), int(lab[q])}, key=lambda g: len(groups[g]))
        g = next((g for g in cands if len(groups[g]) < C), None)
        if g is None:
            g = R - 1 if len(groups[R - 1]) < C else min(range(R), key=lambda g: len(groups[g]))
        groups[g].append(k)
    return groups


def leaves_init(tg, R, B, C, kind="df", rule="roundrobin", overlap=0.95, seed=0, ridge=1e-6, nnls=False):
    """葉子起點：K = R*C 片葉子分群，每群由葉子的特徵向量依 |mu| 挑 B 個，w 取非負的最小平方投影。"""
    rng = np.random.default_rng(seed)
    K = R * C
    if kind == "df":
        lam, Q = tg.eig()
        vecs = (Q[:, :K] * np.sqrt(np.clip(lam[:K], 0, None))).T
    else:
        vecs, piv = pivoted_cholesky(tg.Ts_np, K, with_pivots=True)
    L = leaf_matrices(tg, vecs)
    if rule == "region":
        groups = regional_groups(tg, piv, R, C, seed)
    elif rule == "roundrobin":
        groups = [list(range(r, K, R)) for r in range(R)]
    else:
        groups = [list(range(r * C, (r + 1) * C)) for r in range(R)]
    U = np.zeros((R, B, N))
    w = np.zeros((R, B, C))
    for r, ks in enumerate(groups):
        cand, wt = [], []
        for k in ks:
            mu, E = np.linalg.eigh(L[k])
            cand.append(E.T)
            wt.append(np.abs(mu))
        cand, wt = np.concatenate(cand), np.concatenate(wt)
        chosen = []
        for i in np.argsort(-wt):
            if chosen and np.max(np.abs(np.array(chosen) @ cand[i])) > overlap:
                continue
            chosen.append(cand[i])
            if len(chosen) == B:
                break
        while len(chosen) < B:
            v = rng.standard_normal(N)
            chosen.append(v / np.linalg.norm(v))
        U[r] = np.array(chosen)
        M = (U[r] @ U[r].T) ** 2 + ridge * np.eye(B)
        for c, k in enumerate(ks):
            Lk = L[k] if np.trace(L[k]) >= 0 else -L[k]
            rhs = np.einsum("bp,pq,bq->b", U[r], Lk, U[r])
            if nnls:  # 真正的非負最小平方（向量幾乎平行時，先解再截斷會爆掉）
                from scipy.optimize import nnls as _nnls
                Lc = np.linalg.cholesky(M)
                w[r, :, c] = _nnls(Lc.T, np.linalg.solve(Lc, rhs), maxiter=2000)[0]
            else:
                w[r, :, c] = np.clip(np.linalg.solve(M, rhs), 0, None)
    return U, w


# ---------------------------------------------------------------------------
# 區域起點：軌域先依庫侖距離分成 R-1 個空間區域，每群的向量集中在自己的區域，最後一群管全域
# （診斷時看到公開解的群有這種分工；這裡只用 FCIDUMP 的 (pp|qq)、(pq|pq)，不用公開表的任何數值）
# ---------------------------------------------------------------------------


def coulomb_exchange(tg):
    """J_pq = (pp|qq)、K_pq = (pq|pq)（原始 FCIDUMP，沒有 S 位移），快取在 out/。"""
    cache = core.OUT / "cache_jk.npz"
    if cache.exists():
        with np.load(cache) as d:
            return d["J"], d["K"]
    tei = tg.ref["tei"]
    idx = np.arange(N)
    J = tei[idx[:, None], idx[:, None], idx[None, :], idx[None, :]]
    K = tei[idx[:, None], idx[None, :], idx[:, None], idx[None, :]]
    np.savez(cache, J=J, K=K)
    return J, K


def regions(J, n, seed=0, restarts=20):
    """k-medoids：距離 d_pq = 1/J_pq（庫侖積分約等於 1/距離），回傳每個軌域的區域編號。"""
    rng = np.random.default_rng(seed)
    d = 1.0 / np.maximum(J, 1e-6)
    np.fill_diagonal(d, 0.0)
    best = None
    for _ in range(restarts):
        med = rng.choice(N, size=n, replace=False)
        for _ in range(50):
            lab = d[:, med].argmin(axis=1)
            new = med.copy()
            for g in range(n):
                members = np.where(lab == g)[0]
                if len(members):
                    new[g] = members[d[np.ix_(members, members)].sum(axis=0).argmin()]
            if np.array_equal(new, med):
                break
            med = new
        cost = d[np.arange(N), med[lab]].sum()
        if best is None or cost < best[0]:
            best = (cost, lab.copy())
    return best[1]


def region_init(tg, R, B, C, seed=0, e_count=None, noise=0.05, frac=0.5, global_groups=1):
    """區域起點。每個區域群：e_q（由近到遠）+ (e_p ± e_q)/sqrt2（p 在區域內、(pq|pq) 由大到小）。"""
    rng = np.random.default_rng(seed)
    J, K = coulomb_exchange(tg)
    nreg = R - global_groups
    lab = regions(J, nreg, seed)
    Kx = K.copy()
    np.fill_diagonal(Kx, 0.0)
    e_count = min(N, B // 2) if e_count is None else e_count
    U = np.zeros((R, B, N))
    for r in range(R):
        home = np.where(lab == r)[0] if r < nreg else np.arange(N)
        prox = J[:, home].max(axis=1)
        if r >= nreg:
            prox = rng.random(N)
        order = np.argsort(-prox)[:e_count]
        vecs = [np.eye(N)[q] for q in order]
        # 配對向量：至少一個軌域在區域內
        cand = [(Kx[p, q], p, q) for p in home for q in range(N) if q != p and (q not in home or q > p)]
        cand.sort(reverse=True)
        i = 0
        while len(vecs) < B and i < len(cand):
            _, p, q = cand[i]
            for sgn in (1.0, -1.0):
                if len(vecs) < B:
                    v = np.zeros(N)
                    v[p], v[q] = 1.0, sgn
                    vecs.append(v)
            i += 1
        while len(vecs) < B:
            vecs.append(rng.standard_normal(N))
        U[r] = np.array(vecs)
    U += noise * rng.standard_normal(U.shape)
    U /= np.linalg.norm(U, axis=-1, keepdims=True)
    w = np.abs(rng.standard_normal((R, B, C)))
    return U, rescale(tg, U, w, frac)


def make(tg, kind, R, B, C, seed=0):
    if kind == "random":
        return random_init(tg, R, B, C, seed)
    if kind == "local":
        return local_init(tg, R, B, C, seed)
    if kind in ("df", "chol"):
        return leaves_init(tg, R, B, C, kind=kind, seed=seed)
    if kind == "cholr":
        return leaves_init(tg, R, B, C, kind="chol", rule="region", seed=seed, nnls=True)
    if kind == "choln":
        return leaves_init(tg, R, B, C, kind="chol", seed=seed, nnls=True)
    if kind == "region":
        return region_init(tg, R, B, C, seed)
    if kind == "cholc":
        return leaves_init(tg, R, B, C, kind="chol", rule="contiguous", seed=seed)
    raise ValueError(kind)
