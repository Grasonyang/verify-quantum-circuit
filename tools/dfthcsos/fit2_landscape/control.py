"""校準第 1 階：用自己的 error_2 程式評估公開分解，和官方 dfthc_math 對照（必須一致）。

    uv run python tools/dfthcsos/fit2_landscape/control.py
另外印出公開解的結構（之後診斷「沼澤在哪」要對照）。
"""

import core  # 一定要最先 import：它在 numpy 載入前把 BLAS 設成單執行緒
import json

import numpy as np
import torch



def structure(tg, U, w, h, lam=None, Q=None):
    """一組解的結構統計（numpy）：局域性、群內重疊、w 的稀疏度、各群貢獻。"""
    R, B, C = w.shape
    pr = 1.0 / np.sum(U**4, axis=-1)  # 參與率：向量大約落在幾個軌域上
    out = {"participation_mean": float(pr.mean()), "participation_median": float(np.median(pr)),
           "w_zero_frac": float(np.mean(w <= 1e-9)), "w_neg_frac": float(np.mean(w < -1e-9)),
           "h_max": float(np.abs(h).max()), "h_nonzero": int(np.sum(np.abs(h) > 1e-9))}
    conds, maxov, dead = [], [], []
    for r in range(R):
        G = U[r] @ U[r].T
        M = G**2
        ev = np.linalg.eigvalsh(M)
        conds.append(float(ev[-1] / max(ev[0], 1e-300)))
        maxov.append(float(np.mean(np.max(np.abs(G) - np.eye(B), axis=1))))
        dead.append(int(np.sum(np.abs(w[r]).sum(axis=1) < 1e-6)))
    out.update(gram_cond=conds, mean_max_overlap=maxov, dead_vectors=dead)
    # 各群貢獻：||sum_c x_rc x_rc^T||_F 與每欄 ||X_rc||_F^2
    Ut, wt = torch.tensor(U, device=tg.device, dtype=tg.dtype), torch.tensor(w, device=tg.device, dtype=tg.dtype)
    X = tg.columns(Ut, wt).reshape(R, C, -1)
    out["group_norm"] = [float(torch.linalg.matrix_norm(X[r] @ X[r].T)) for r in range(R)]
    coln = (X * X).sum(-1).sqrt()
    out["col_norm_min_max"] = [float(coln.min()), float(coln.max())]
    # 軌域支撐：每群的向量把重量放在哪些軌域（看群有沒有空間分工）
    occ = (U**2).sum(axis=1)  # (R, 76)
    out["group_orbital_entropy"] = [float(np.exp(-np.sum((o / o.sum()) * np.log(o / o.sum() + 1e-300)))) for o in occ]
    if lam is not None:
        # 殘差在 T 特徵方向上的分佈：E = Q^T (T - X^T X) Q，分段的 Frobenius 範數
        Qt = torch.tensor(Q, device=tg.device, dtype=tg.dtype)
        Xf = X.reshape(R * C, -1)
        E = Qt.T @ (tg.Ts - Xf.T @ Xf) @ Qt
        edges = [0, 50, 100, 200, 300, 405, 600, 1000, core.D]
        blk = np.zeros((len(edges) - 1,) * 2)
        for i in range(len(edges) - 1):
            for j in range(len(edges) - 1):
                blk[i, j] = float(torch.linalg.matrix_norm(E[edges[i]:edges[i + 1], edges[j]:edges[j + 1]]))
        out["resid_blocks_edges"] = edges
        out["resid_blocks"] = np.round(blk, 5).tolist()
    return out


def main():
    core.limit_gpu()
    tg = core.Target(dtype=torch.float64, need_eig=True)
    pub = core.load_public()
    U, w, h = pub["U"], pub["w"], pub["h"]
    Ut = torch.tensor(U, device="cuda", dtype=torch.float64)
    wt = torch.tensor(w, device="cuda", dtype=torch.float64)
    mine = float(tg.e2sq(Ut, wt).sqrt())
    mine32 = float(tg.to(torch.float32).e2sq(Ut.float(), wt.float()).sqrt())
    lt = {k: float(v) for k, v in tg.lam_terms(Ut, wt, torch.tensor(h, device="cuda")).items()}
    # 官方：量化 word + 公開的一體向量（整份提交的數字）
    off_words = inputs_official(tg, pub)
    # 官方：同一組二體向量，一體向量改取 h1' 特徵向量（連續評估的基準）
    off_cont = tg.official(U, w, h)
    res = {"mine_fp64_error_2": mine, "mine_fp32_error_2": mine32, "mine_lam_terms": lt,
           "official_words": {k: float(v) for k, v in off_words.items()},
           "official_vectors": {k: float(v) for k, v in off_cont.items()},
           "abs_diff_error_2": abs(mine - float(off_words["error_2"])),
           "T_norm": float(np.sqrt(tg.TT)), "offsym": tg.offsym,
           "best_rank405": float(np.sqrt(np.sum(tg.lam[405:] ** 2) + tg.offsym)),
           "structure": structure(tg, U, w, h, tg.lam, tg.Q)}
    (core.OUT / "control.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def inputs_official(tg, pub):
    import inputs

    return inputs.official_metrics(tg.ref, pub["words"], pub["tree"], 7, pub["w"], pub["h"])


if __name__ == "__main__":
    main()
