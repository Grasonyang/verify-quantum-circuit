"""起點（都不使用公開分解的向量或權重）。

df    ：FCIDUMP 兩體張量的特徵分解（DF 葉子）分到 R 塊，每塊從葉子的特徵向量挑 B 個方向
        （沿用 tools/dfthcsos/dfinit.py 的 initial_vectors / initial_weights，和對照組 gpu_train.py 同一個起點，
        只差對照組另外先在 CPU 擬 300 步 w）。
rand  ：亂數單位向量、小的正權重。
atom  ：照「原子」分組。只用 FCIDUMP 本身的積分：交換積分 K_pq = (pq|pq) 大的軌域在同一顆原子上
        （FeMoco 的每顆金屬有 5 個 d 軌域，彼此的 K 約 0.02～0.09，其他軌域對之間幾乎是 0）。
        先找出 R - 1 個「中心」（5 個軌域一團），每組的向量 = 中心軌域的單軌域 e_p、中心內的軌域對
        (e_p +- e_q)/sqrt2、和中心最有關的鄰居軌域的 e_q 與 (e_p +- e_q)/sqrt2；最後一組是「全域」組
        （76 個 e_p 加上 K 最大的軌域對）。權重是小的正亂數，之後先固定向量只擬權重。
        （公開分解的統計也顯示它是 8 個金屬中心 + 1 個全域組的結構，這裡只借用這個觀察，
        不使用它的任何向量或權重。）
"""

import numpy as np

import core


def df_target(tg):
    """qat.Target（T_sym 的特徵分解），算一次存快取。"""
    import qat

    cache = core.OUT / "eig_cache.npz"
    t = qat.Target.__new__(qat.Target)
    t.iu = np.triu_indices(core.N)
    t.wgt = np.where(t.iu[0] == t.iu[1], 1.0, np.sqrt(2.0))
    t.TT = tg["TT"]
    if cache.exists():
        with np.load(cache) as d:
            lam, Q = d["lam"], d["Q"]
    else:
        import torch

        lam, Q = torch.linalg.eigh(torch.tensor(tg["Ts"], device="cuda"))  # GPU 上幾秒
        lam, Q = lam.cpu().numpy(), Q.cpu().numpy()
        np.savez(cache, lam=lam, Q=Q)
    keep = np.abs(lam) > 1e-6
    t.lam, t.Q = lam[keep], np.ascontiguousarray(Q[:, keep])
    return t


def make(tg, kind, R, B, C, seed=0):
    """回傳 U (R,B,76) 單位向量、w (R,B,C) >= 0。"""
    rng = np.random.default_rng(seed)
    if kind == "df":
        import dfinit

        t = df_target(tg)
        U = dfinit.initial_vectors(t, R, B, C, seed=seed)
        w = dfinit.initial_weights(t, U, R, B, C)
        return U.reshape(R, B, core.N), w
    if kind == "rand":
        U = rng.standard_normal((R, B, core.N))
        U /= np.linalg.norm(U, axis=-1, keepdims=True)
        # 尺度：sum_rc X (x) X 的大小約等於 ||T||
        w = np.abs(rng.standard_normal((R, B, C))) * 0.05
        return U, w
    if kind == "atom":
        return atom_init(tg, R, B, C, rng)
    raise ValueError(kind)


def atom_clusters(tg, n, size=5):
    """用交換積分 K 找 n 個中心：每次挑「團內最小 K」最大的一團（一個軌域加上和它 K 最大的 size-1 個）。"""
    tei = tg["ref"]["tei"]
    K = np.einsum("pqpq->pq", tei).copy()
    np.fill_diagonal(K, 0)
    left, clusters = set(range(core.N)), []
    for _ in range(n):
        idx = sorted(left)
        best, best_q = None, -1.0
        for p in idx:
            cl = [p] + sorted((q for q in idx if q != p), key=lambda q: -K[p, q])[:size - 1]
            sub = K[np.ix_(cl, cl)]
            q = sub[~np.eye(size, dtype=bool)].min() + 1e-3 * sub.sum()
            if q > best_q:
                best, best_q = sorted(cl), q
        clusters.append(best)
        left -= set(best)
    return clusters, K


def atom_init(tg, R, B, C, rng, noise=0.03, wscale=0.02, n_global=1):
    clusters, K = atom_clusters(tg, R - n_global)
    J = np.einsum("ppqq->pq", tg["ref"]["tei"])
    N = core.N

    def single(p):
        v = np.zeros(N)
        v[p] = 1
        return v

    def pair(p, q, sgn):
        v = np.zeros(N)
        v[p], v[q] = 1, sgn
        return v / np.sqrt(2)

    U = []
    for cl in clusters:
        vecs = [single(p) for p in cl]
        vecs += [pair(p, q, s) for i, p in enumerate(cl) for q in cl[i + 1:] for s in (1, -1)]
        others = [q for q in range(N) if q not in cl]
        score = {q: K[cl, q].sum() + 0.05 * J[cl, q].sum() for q in others}
        others.sort(key=lambda q: -score[q])
        rest = B - len(vecs)
        n_single = min(rest // 3, len(others))
        vecs += [single(q) for q in others[:n_single]]
        cand = sorted(((K[p, q], p, q) for p in cl for q in others), reverse=True)
        k = 0
        while len(vecs) + 2 <= B:
            _, p, q = cand[k]
            vecs += [pair(p, q, 1), pair(p, q, -1)]
            k += 1
        while len(vecs) < B:
            vecs.append(single(others[n_single + len(vecs) - B]))
        U.append(np.array(vecs[:B]))
    for _ in range(n_global):
        vecs = [single(p) for p in range(N)][:B]
        cand = sorted(((K[p, q], p, q) for p in range(N) for q in range(p + 1, N)), reverse=True)
        k = 0
        while len(vecs) < B:
            _, p, q = cand[k]
            vecs.append(pair(p, q, 1 if k % 2 == 0 else -1))
            k += 1
        U.append(np.array(vecs))
    U = np.array(U) + noise * rng.standard_normal((R, B, N))
    U /= np.linalg.norm(U, axis=-1, keepdims=True)
    w = np.abs(rng.standard_normal((R, B, C))) * wscale
    return U, w
