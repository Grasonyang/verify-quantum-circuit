"""新形狀的連續解（issue #44）：從 FCIDUMP 的 DF 特徵分解初始化，再連續（不量化）訓練。

不從公開分解硬拆：
  1. T（FCIDUMP 的 (pq|rs) 加 S 位移，對稱座標 2926 維）做特徵分解，T = sum_k lam_k q_k q_k^T。
     每個特徵向量攤回 76 x 76 的對稱矩陣就是一片 DF 葉子 L_k = sqrt(lam_k) mat(q_k)。
  2. 葉子分到 R 個區塊（每塊 C 片）；每片葉子再做一次特徵分解 L_k = sum_i mu_ki e_ki e_ki^T，
     把同一塊的 e_ki 依 |mu_ki| 排序，挑 B 個不重複的方向當這塊的二體向量 u_b。
  3. 向量固定、只擬 w >= 0（L-BFGS-B），之後向量與 w 一起連續訓練 error_2。
     向量用直角座標 u = v / |v|（optimize_cartesian），不用 Givens 角度：同樣步數下降得比
     retrain.py 的角度 + 前置調整快，存檔時再用 qat.encode 換回角度（精確）。
  4. error_2 夠低之後，向量固定做帶限制的 refit（fit.refine，最小化 lambda_eff，
     限制 error_2、E_gap），一體向量取 h1' 的特徵向量（連續時 error_1 = 0），最後用官方
     evaluate_dfthc_vectors（不量化）複核。

用法：
    .venv/bin/python tools/dfthcsos/dfinit.py train --R 18 --B 63 --C 23 --out results/t44/c18.npz
    .venv/bin/python tools/dfthcsos/dfinit.py train --R 18 --B 63 --C 23 --start results/t44/c18.npz --out ...
    .venv/bin/python tools/dfthcsos/dfinit.py refit --R 18 --B 63 --C 23 --start results/t44/c18.npz --out ...
記憶體約 1.5 GB；單執行緒每步約 0.16 秒。
npz 的內容同 retrain.py（theta：二體角度，7 位元 word 單位、連續；w；h）；refit 的輸出另有
theta1（一體向量 = h1' 特徵向量的角度，連續）。
"""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np

import qat

N = 76


def leaf_matrix(target, k):
    """第 k 片 DF 葉子（依特徵值由大到小）：sqrt(lam_k) * mat(q_k)，76 x 76 對稱。"""
    order = np.argsort(-target.lam)
    j = order[k]
    M = np.zeros((N, N))
    M[target.iu] = target.Q[:, j] / target.wgt * np.sqrt(max(target.lam[j], 0.0))
    return M + M.T - np.diag(np.diag(M))


def assign_leaves(R, C, rule="roundrobin"):
    """R*C 片葉子分到 R 個區塊。roundrobin：第 k 片給 k mod R（大、小葉子平均分）；
    snake：0..R-1 再 R-1..0（每塊的總量更平均）；contiguous：連續 C 片一塊。"""
    K = R * C
    if rule == "contiguous":
        return [list(range(r * C, (r + 1) * C)) for r in range(R)]
    blocks = [[] for _ in range(R)]
    for k in range(K):
        lap, pos = divmod(k, R)
        r = pos if (rule == "roundrobin" or lap % 2 == 0) else R - 1 - pos
        blocks[r].append(k)
    return blocks


def pick_vectors(leaves, B, overlap=0.95, rng=None):
    """同一塊的葉子各自特徵分解，依 |mu| 由大到小挑 B 個方向（和已挑的 |內積| > overlap 就跳過）。"""
    cand, weight = [], []
    for L in leaves:
        mu, E = np.linalg.eigh(L)
        cand.append(E.T)
        weight.append(np.abs(mu))
    cand = np.concatenate(cand)
    weight = np.concatenate(weight)
    chosen = []
    for i in np.argsort(-weight):
        v = cand[i]
        if chosen and np.max(np.abs(np.array(chosen) @ v)) > overlap:
            continue
        chosen.append(v)
        if len(chosen) == B:
            break
    rng = np.random.default_rng(0) if rng is None else rng
    while len(chosen) < B:  # 方向不夠時補亂數向量
        v = rng.standard_normal(N)
        chosen.append(v / np.linalg.norm(v))
    return np.array(chosen)


def initial_vectors(target, R, B, C, rule="roundrobin", overlap=0.95, seed=0):
    """二體向量的起點 (R*B, N)：每塊從自己那 C 片 DF 葉子的特徵向量挑 B 個。"""
    rng = np.random.default_rng(seed)
    U = []
    for ks in assign_leaves(R, C, rule):
        U.append(pick_vectors([leaf_matrix(target, k) for k in ks], B, overlap, rng))
    return np.concatenate(U)


def initial_weights(target, U, R, B, C, assign_rule="roundrobin"):
    """w 的起點：每欄 (r, c) 是第 c 片葉子正的部分在 u_b u_b^T 上的投影（截成 >= 0）。"""
    w = np.zeros((R, B, C))
    for r, ks in enumerate(assign_leaves(R, C, assign_rule)):
        Ur = U[r * B:(r + 1) * B]
        M = (Ur @ Ur.T) ** 2
        for c, k in enumerate(ks):
            L = leaf_matrix(target, k)
            if np.trace(L) < 0:
                L = -L  # 整片變號不影響 L⊗L
            rhs = np.einsum("bp,pq,bq->b", Ur, L, Ur)
            w[r, :, c] = np.clip(np.linalg.lstsq(M + 1e-6 * np.eye(B), rhs, rcond=None)[0], 0, None)
    return w


def start_point(trainer_cls, R, B, C, rule="roundrobin", overlap=0.95, fitw_iters=300, seed=0, log=print):
    """DF 起點：回傳已經擬好 w 的 Trainer。"""
    import feasibility
    import inputs

    ref = inputs.read_reference()
    target = qat.Target.from_reference(ref, tol=1e-6)
    base_tree = feasibility.load_base()[1]
    U = initial_vectors(target, R, B, C, rule, overlap, seed)
    w = initial_weights(target, U, R, B, C, rule)
    theta = qat.encode(U, base_tree, 7)
    h = np.zeros((R, C))
    tr = trainer_cls(R, B, C, 7, init=(theta, w, h), ref=ref, target=target)
    log(f"DF 起點 ({R},{B},{C})：葉子分法 {rule}，error_2 = {tr.error2():.6f}")
    tr.w, e2 = tr.fit_w(tr.theta, fitw_iters)
    log(f"   只擬 w（{fitw_iters} 步）：error_2 = {e2:.6f}")
    return tr


# ---------------------------------------------------------------------------
# 直角座標的連續最佳化：向量用 76 維的 v，u = v / |v|（不經過 Givens 角度）
# ---------------------------------------------------------------------------


def optimize_cartesian(model, U, w, iters, scale=None):
    """U（單位向量）與 w >= 0 一起跑 L-BFGS-B，最小化 error_2^2。

    角度參數化在振幅小的地方條件數很差（#10 要前置調整）；直角座標 u = v / |v| 沒有這個問題，
    最後再用 qat.encode 換回角度（精確）。scale：向量座標乘上的比例，讓兩組梯度同量級。
    回傳 (U, w, error_2)。
    """
    from scipy.optimize import minimize

    shape, nu = w.shape, U.size
    if scale is None:
        _, gU, gw = model.error2(U, w)
        gU = gU - np.sum(gU * U, axis=1, keepdims=True) * U
        scale = float(np.sqrt(np.mean(gw**2)) / max(np.sqrt(np.mean(gU**2)), 1e-30))

    def fun(x):
        V = x[:nu].reshape(U.shape) * scale
        norm = np.linalg.norm(V, axis=1, keepdims=True)
        Un = V / norm
        value, gU, gw = model.error2(Un, x[nu:].reshape(shape))
        gV = (gU - np.sum(gU * Un, axis=1, keepdims=True) * Un) / norm  # 投影掉長度方向
        return value, np.concatenate([(gV * scale).ravel(), gw.ravel()])

    x0 = np.concatenate([(U / scale).ravel(), w.ravel()])
    res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=[(None, None)] * nu + [(0, None)] * w.size,
                   options={"maxiter": iters, "maxcor": 50, "ftol": 0, "gtol": 1e-14})
    V = res.x[:nu].reshape(U.shape)
    return V / np.linalg.norm(V, axis=1, keepdims=True), res.x[nu:].reshape(shape), float(np.sqrt(max(res.fun, 0)))


# ---------------------------------------------------------------------------
# 連續解的 refit 與官方複核
# ---------------------------------------------------------------------------


def one_body_vectors(ref, U, w, h):
    """h1' 的特徵向量（列）：連續時一體向量直接取它們，error_1 = 0。"""
    t = w.sum(axis=1) + h
    z = np.einsum("rbc,rc->rb", w, t).reshape(-1)
    h1_thc = ref["oei"] - 0.5 * np.einsum("prrq->pq", ref["tei"])
    H0 = h1_thc - 0.5 * ref["electrons"] * ref["S"] + ref["beta_1"] * np.eye(N)
    _, vec = np.linalg.eigh(H0 + (U.T * z) @ U)
    return vec.T


def refit(ref, U, w, h, e2_target, margin=1e-6, rounds=8, iters=400, log=print):
    """向量固定，(w, h) 最小化 lambda_eff，限制 error_2 <= e2_target、E_gap >= 3.914898 + margin。

    error_1 不限制：連續時一體向量最後取 h1' 的特徵向量，error_1 = 0。
    """
    import fit
    import model

    R, B, _ = w.shape
    vectors = np.concatenate([one_body_vectors(ref, U, w, h), U])
    pb = model.Problem(vectors, R, B, ref["oei"], ref["tei"], ref["S"], ref["beta_1"], ref["electrons"], ref["ecore"])
    class NoError1(fit.Targets):
        """error_1 的限制永遠是 -1、梯度 0（乘子估計成 0，不會進入懲罰）。"""

        def constraints(self, m):
            c = super().constraints(m)
            c[0] = -1.0
            return c

        def constraint_grads(self, m):
            g = super().constraint_grads(m)
            g[0] = np.zeros_like(g[0])
            return g

    targets = NoError1(margin)
    targets.e2 = e2_target
    w, h = fit.refine(pb, w, h, targets, rounds=rounds, iters=iters, log=log)
    try:
        w, h = fit.land(pb, w, h, targets, log=lambda text: None)
    except RuntimeError as err:
        log(f"   land 失敗：{err}")
    return w, h


def official_continuous(ref, U, w, h):
    """官方 evaluate_dfthc_vectors（不量化）：一體向量取 h1' 的特徵向量。"""
    import inputs  # noqa: F401  （把官方 verifiers 放進 sys.path）
    from dfthcsos.scoreinfra import dfthc_math, reference

    V = one_body_vectors(ref, U, w, h)
    W = -(w.sum(axis=1) + h)
    return dfthc_math.evaluate_dfthc_vectors(
        np.concatenate([V, U]), w, W, ref["S"], ref["beta_1"],
        {"oei": ref["oei"], "tei": ref["tei"], "electrons": ref["electrons"], "ecore": ref["ecore"]},
        energy_upper=reference.UPPER_ENERGY)


def rounding_hint(tr, w_iters=300):
    """給 #45 的參考：角度直接四捨五入成 7 位元 word 後的 error_2（同一組 w、只重擬 w）。"""
    words = np.round(tr.theta)
    same_w = tr.error2(words)
    _, refit_w = tr.fit_w(words, w_iters)
    return same_w, refit_w


def main():
    import argparse
    import json
    import sys
    import time
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import feasibility
    import inputs
    import retrain

    parser = argparse.ArgumentParser(description="dfthcsos 新形狀：DF 起點、直角座標連續訓練、連續解的 refit（#44）")
    parser.add_argument("mode", choices=["train", "refit"])
    parser.add_argument("--R", type=int, required=True)
    parser.add_argument("--B", type=int, required=True)
    parser.add_argument("--C", type=int, required=True)
    parser.add_argument("--start", type=Path, help="接續的 npz（theta、w、h）；train 沒給就從 DF 起點開始")
    parser.add_argument("--rounds", type=int, default=20, help="train：輪數；refit：augmented Lagrangian 輪數")
    parser.add_argument("--iters", type=int, default=500, help="每輪的 L-BFGS-B 步數")
    parser.add_argument("--stop", type=float, default=0.002, help="train：一輪的相對進步小於這個就停")
    parser.add_argument("--e2-slack", type=float, default=2e-4, help="refit：error_2 的限制 = 連續最佳 + slack")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--json", type=Path, help="結果附加到這個 JSON lines 檔")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    log = feasibility.log
    t0 = time.time()
    R, B, C = args.R, args.B, args.C
    ref = inputs.read_reference()
    tree = feasibility.load_base()[1]
    result = {"mode": args.mode, "shape": [R, B, C, 7], "start": str(args.start)}
    if args.mode == "train":
        if args.start is None:
            tr = start_point(retrain.Trainer, R, B, C, seed=args.seed, log=log)
        else:
            tr = retrain.Trainer(R, B, C, 7, start=args.start, ref=ref)
        U, w, last = qat.decode(tr.theta, tree, 7), tr.w, tr.error2()
        history = [last]
        for k in range(args.rounds):
            U, w, e2 = optimize_cartesian(tr.model, U, w, args.iters)
            tr.theta, tr.w = qat.encode(U, tree, 7), w
            tr.save(args.out)
            history.append(e2)
            log(f"   ({R},{B},{C}) 第 {k + 1} 輪：連續 error_2 = {e2:.6f}（{time.time() - t0:.0f} 秒）")
            if e2 > (1 - args.stop) * last:
                break
            last = e2
        result.update(history=history, e2=history[-1], iters=args.iters)
    else:
        tr = retrain.Trainer(R, B, C, 7, start=args.start, ref=ref)
        U = qat.decode(tr.theta, tree, 7)
        e2 = tr.error2()
        log(f"({R},{B},{C}) 連續 error_2 = {e2:.6f}；refit 限制 error_2 <= {e2 + args.e2_slack:.6f}")
        w, h = refit(ref, U, tr.w, tr.h, e2 + args.e2_slack, rounds=args.rounds, iters=args.iters, log=log)
        m = official_continuous(ref, U, w, h)
        tr.w, tr.h = w, h
        same_w, refit_w = rounding_hint(tr)
        V = one_body_vectors(ref, U, w, h)
        tr.save(args.out, theta1=qat.encode(V, tree, 7))
        result.update({k: float(m[k]) for k in ("error_1", "error_2", "E_gap", "Lambda", "lambda_eff")})
        result.update(e2_unconstrained=e2, e2_round_same_w=same_w, e2_round_refit_w=refit_w)
        log("   官方（連續）：" + "  ".join(f"{k} = {result[k]:.6f}" for k in
                                         ("error_1", "error_2", "E_gap", "Lambda", "lambda_eff")))
        log(f"   直接四捨五入成 7 位元：error_2 = {same_w:.5f}（同一組 w）／{refit_w:.5f}（重擬 w）")
    result["seconds"] = round(time.time() - t0)
    if args.json:
        with args.json.open("a") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()

