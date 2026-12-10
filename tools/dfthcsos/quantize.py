"""量化方法（issue #45）：把二體角度放到 brot 位元的整數格點上，同時讓 error_2 盡量低。

三個模式（格點上的 error_2 都用 wordsearch.WordSearch 的增量公式精確計算，改成對稱座標）：

  freeze：從連續解逐步凍結。每階段把一批角度四捨五入固定，其餘角度（連續）與 w 再跑 L-BFGS-B，
          最後全部凍結後接 cd。順序 sensitive（先凍結敏感度 (振幅 * 向量權重)^2 最大的）比
          #10 的 cheap（先凍結捨入代價最小的）好很多。
  cd：    座標下降。每個位址一次評估一批候選（75 個 word 各 ±step，可加振幅最大的幾個角度兩兩 ±1），
          只收 error_2 變小的改動；同一個位址可以連收 reps 次。每輪掃完用 L-BFGS-B 重擬 w。
          --start 的 theta 會先四捨五入；沒給就用公開 word。
  lns：   大鄰域搜尋。每輪挑一批向量放回連續、最佳化後再凍結 + cd，變好才收下。

用法：
    .venv/bin/python tools/dfthcsos/quantize.py freeze --start cont.npz --order sensitive \
        --fracs 0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.7,1.0 --steps 1,2 --reps 4 --sweeps 25 --out q.npz
    .venv/bin/python tools/dfthcsos/quantize.py cd --start q.npz --steps 1,2 --reps 4 --sweeps 40 --out q2.npz
    .venv/bin/python tools/dfthcsos/quantize.py cd --sweeps 8 --out pub.npz          # 從公開 word（對照）
記憶體約 1.5 GB；單執行緒 freeze 每階段約 2～3 分鐘，cd 一輪約 1～1.5 分鐘。
npz：theta（brot 位元的整數 word）、w、h、brot。
"""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feasibility  # noqa: E402
import fit  # noqa: E402
import inputs  # noqa: E402
import model  # noqa: E402
import qat  # noqa: E402
import retrain  # noqa: E402
import wordsearch  # noqa: E402

N = inputs.N_ORBITALS
log = feasibility.log


class Lattice:
    """格點上的狀態與增量評估（公式同 wordsearch.WordSearch，但改用對稱座標：u u^T 只存上三角
    2926 維、非對角乘 sqrt2，T 也是 2926 x 2926，矩陣乘法省一半以上）。

    候選比 WordSearch 多：多種步長、振幅最大的 k 個角度兩兩 ±1（向量層級的格點移動）。
    words 只有二體位址 (R*B, n-1)；Ts 是 T 在對稱座標的矩陣，TT = ||T||_F^2。
    """

    def __init__(self, Ts, TT, words, tree, brot, R, B, w, steps=(1,), pairs=0, top=3):
        self.tree, self.brot, self.R, self.B = tree, brot, R, B
        self.steps, self.pairs, self.top = tuple(steps), pairs, top
        self.words = words.copy()
        self.U = inputs.decode_vectors(words, tree, brot)
        n = self.U.shape[1]
        self.iu = np.triu_indices(n)
        self.wgt = np.where(self.iu[0] == self.iu[1], 1.0, np.sqrt(2.0))
        self.Ts, self.TT = Ts, TT
        self.P = self.sym(self.U)
        self.TP = self.Ts @ self.P.T  # (2926, RB)，第 j 行是 T P_j
        self.M = (self.U @ self.U.T) ** 2
        self.set_weights(w)

    def sym(self, U):
        return U[:, self.iu[0]] * U[:, self.iu[1]] * self.wgt

    def set_weights(self, w):
        self.w = w
        R, B = self.R, self.B
        self.K = np.zeros((R * B, R * B))
        for r in range(R):
            s = slice(r * B, (r + 1) * B)
            self.K[s, s] = w[r] @ w[r].T
        self.KMK = self.K @ self.M @ self.K

    def error2sq(self):
        """完整重算一次 error_2^2。"""
        B = self.B
        linear = 0.0
        for r in range(self.R):
            s = slice(r * B, (r + 1) * B)
            linear += np.sum(self.K[s, s] * (self.P[s] @ self.TP[:, s]))
        return float(np.sum(self.M * self.KMK) - 2 * linear + self.TT)

    def candidates(self, a):
        base = self.words[a]
        n = base.size
        rows = []
        for step in self.steps:
            for sign in (1, -1):
                cand = np.repeat(base[None, :], n, axis=0)
                cand[np.arange(n), np.arange(n)] += sign * step
                rows.append(cand)
        if self.pairs > 1:
            # 向量層級：振幅最大的 k 個角度兩兩一起動（一個角度動時，另一個角度補償）
            amp = retrain.amplitude(base[None, :].astype(float), self.tree, self.brot)[0]
            top = np.argsort(-amp)[: self.pairs]
            pair_rows = []
            for i in range(len(top)):
                for j in range(i + 1, len(top)):
                    for si in (1, -1):
                        for sj in (1, -1):
                            row = base.copy()
                            row[top[i]] += si
                            row[top[j]] += sj
                            pair_rows.append(row)
            rows.append(np.array(pair_rows))
        return np.concatenate(rows) % (1 << self.brot)

    def deltas(self, a, Uc):
        """每個候選向量讓 error_2^2 改變多少（少了 dP^T T dP 那一項，之後只對前幾名補上）。"""
        R, B = self.R, self.B
        r, i = divmod(a, B)
        s = slice(r * B, (r + 1) * B)
        d = (Uc @ self.U.T) ** 2 - self.M[a]
        d[:, a] = 0  # 單位向量，M_aa 永遠是 1
        X = np.stack([d[:, q * B:(q + 1) * B] @ self.w[q] for q in range(R)], axis=1)  # (n, R, C)
        dKd = np.sum(X * X, axis=(1, 2))
        Kd_a = X[:, r] @ self.w[r][i]
        K_aa = self.K[a, a]
        quad = 4 * d @ self.KMK[:, a] + 2 * Kd_a**2 + 2 * K_aa * dKd
        dP = self.sym(Uc) - self.P[a]
        dPhi = dP @ self.TP[:, s]
        K_row = self.K[a, s].copy()
        K_row[i] = 0
        linear = -2 * (2 * dPhi @ K_row + K_aa * 2 * dPhi[:, i])
        return quad + linear, dP, d, X

    def try_address(self, a, tol=1e-12):
        """在位址 a 找最好的改動；真的變小就套用，回傳 error_2^2 的改變量（沒改是 0）。"""
        cand = self.candidates(a)
        Uc = inputs.decode_vectors(cand, self.tree, self.brot)
        approx, dP, d, X = self.deltas(a, Uc)
        best = np.argsort(approx)[: self.top]
        TdP = self.Ts @ dP[best].T
        exact = approx[best] - 2 * self.K[a, a] * np.einsum("kn,nk->k", dP[best], TdP)
        k = int(np.argmin(exact))
        if exact[k] >= -tol:
            return 0.0
        c = best[k]
        self._apply(a, cand[c], Uc[c], d[c], X[c], TdP[:, k])
        return float(exact[k])

    def _apply(self, a, word_row, u, d, X, TdP):
        self.words[a] = word_row
        self.U[a] = u
        self.P[a] = self.sym(u[None, :])[0]
        self.TP[:, a] += TdP
        # K D K = (K e_a)(K d)^T + (K d)(K e_a)^T，D = e_a d^T + d e_a^T
        Kd = np.concatenate([self.w[q] @ X[q] for q in range(self.R)])
        Ke = self.K[:, a]
        self.KMK += np.outer(Ke, Kd) + np.outer(Kd, Ke)
        self.M[a] += d
        self.M[:, a] += d

    def visit(self, a, reps):
        """在位址 a 連續找最好的改動，最多 reps 次；回傳收下的次數與 error_2^2 的總改變。"""
        accepted, total = 0, 0.0
        for _ in range(reps):
            delta = self.try_address(a)
            if delta >= 0:
                break
            accepted += 1
            total += delta
        return accepted, total


def sym_target(ref):
    """T（同 wordsearch.target_matrix）在對稱座標的矩陣 (2926, 2926) 與 ||T||_F^2。"""
    T = wordsearch.target_matrix(ref)
    TT = float(np.sum(T * T))
    iu = np.triu_indices(N)
    wgt = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    idx = iu[0] * N + iu[1]
    return T[np.ix_(idx, idx)] * wgt[:, None] * wgt[None, :], TT


def problem(ref, words, tree, brot, R, B):
    vectors = inputs.decode_vectors(words, tree, brot)
    return model.Problem(vectors, R, B, ref["oei"], ref["tei"], ref["S"], ref["beta_1"], ref["electrons"],
                         ref["ecore"])


def load_start(ref, base, R, B, C, brot, start):
    """起點的 (words 全部位址, w, h)。start 的 theta 會四捨五入到格點。"""
    words, w, h = feasibility.build_variant(ref, base, R, B, C, brot)
    if start is not None:
        with np.load(start) as d:
            theta = d["theta"] * 2.0 ** (brot - 7) if "brot" not in d else d["theta"]
            words[N:] = np.mod(np.round(theta), 1 << brot).astype(np.int64)
            w, h = d["w"], d["h"]
    return words, w, h


def cd_sweeps(ref, tree, words, w, h, R, B, brot, sweeps, steps, pairs, reps, fit_iters, out, seed=0):
    """從格點上的 (words, w) 做 sweeps 輪座標下降，每輪重擬 w。回傳 (words, w, history)。"""
    e2, w = feasibility.error2_floor(problem(ref, words, tree, brot, R, B), w, fit_iters)
    log(f"cd：起點（重擬 w）error_2 = {e2:.6f}")
    lat = Lattice(*sym_target(ref), words[N:], tree, brot, R, B, w, steps, pairs)
    rng = np.random.default_rng(seed)
    history = [{"sweep": 0, "e2": e2}]
    t0 = time.time()
    for k in range(1, sweeps + 1):
        accepted = 0
        for a in rng.permutation(R * B):
            accepted += lat.visit(int(a), reps)[0]
        searched = float(np.sqrt(lat.error2sq()))
        words = np.concatenate([words[:N], lat.words])
        e2, w = feasibility.error2_floor(problem(ref, words, tree, brot, R, B), lat.w, fit_iters)
        lat.set_weights(w)
        log(f"   第 {k} 輪：收下 {accepted} 個改動，搜尋後 {searched:.6f}，重擬 w 後 {e2:.6f}（{time.time() - t0:.0f} 秒）")
        history.append({"sweep": k, "accepted": accepted, "e2_search": searched, "e2": e2,
                        "seconds": round(time.time() - t0)})
        if out:
            np.savez(out, theta=lat.words.astype(float), w=w, h=h, brot=brot)
        if accepted == 0:
            break
    return words, w, history


def freeze(tr, theta, w, fracs, order, iters, pfloor, frozen=None):
    """逐步凍結：每階段把一批角度四捨五入固定，其餘角度（連續）與 w 再用 L-BFGS-B 最佳化。

    fracs 是「一開始沒凍結的角度」裡要凍結的累計比例（最後一個應該是 1.0）。
    order = cheap：先凍結捨入代價 (振幅 * 離格點距離 * 向量權重)^2 最小的（#10 的做法）；
    order = sensitive：先凍結敏感度 (振幅 * 向量權重)^2 最大的（GPTQ 的 act-order：
    難捨入的先做，後面還有很多自由度可以補償）。
    """
    theta, w = theta.copy(), w.copy()
    frozen = np.zeros(theta.shape, bool) if frozen is None else frozen.copy()
    already, total = int(frozen.sum()), int((~frozen).sum())
    history = []
    t0 = time.time()
    for frac in fracs:
        amp = retrain.amplitude(theta, tr.tree, tr.brot)
        wn = np.sqrt(np.sum(w**2, axis=2)).reshape(-1)[:, None]
        if order == "cheap":
            score = (amp * np.abs(theta - np.round(theta)) * wn) ** 2
        else:
            score = -(amp * wn) ** 2
        score[frozen] = -np.inf
        count = already + int(round(frac * total))
        frozen.flat[np.argsort(score, axis=None)[:count]] = True
        theta[frozen] = np.round(theta[frozen])
        theta, w, e2 = optimize_free(tr, theta, w, ~frozen, iters, pfloor)
        history.append({"frac": frac, "e2": e2, "seconds": round(time.time() - t0)})
        log(f"   凍結 {frac:.3f}：error_2 = {e2:.6f}（{time.time() - t0:.0f} 秒）")
    return np.round(theta), w, history


def optimize_free(tr, theta, w, free, iters, pfloor):
    """沒凍結的角度與 w 一起跑 L-BFGS-B（角度用 1 / 振幅 做前置調整，同 retrain.py）。"""
    nfree = int(free.sum())
    U = qat.decode(theta, tr.tree, tr.brot)
    _, gU, gw = tr.model.error2(U, w)
    pre = 1.0 / np.maximum(retrain.amplitude(theta, tr.tree, tr.brot)[free], pfloor)
    if nfree:
        gth = qat.decode_grad(theta, tr.tree, tr.brot, U, gU)[free]
        pre *= float(np.sqrt(np.mean(gw**2)) / max(np.sqrt(np.mean((gth * pre) ** 2)), 1e-30))
    th0, shape = theta.copy(), w.shape

    def fun(x):
        th = th0.copy()
        th[free] += x[:nfree] * pre
        U = qat.decode(th, tr.tree, tr.brot)
        value, gU, gw = tr.model.error2(U, x[nfree:].reshape(shape))
        gth = qat.decode_grad(th, tr.tree, tr.brot, U, gU)[free] * pre
        return value, np.concatenate([gth, gw.ravel()])

    x0 = np.concatenate([np.zeros(nfree), w.ravel()])
    res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=[(None, None)] * nfree + [(0, None)] * w.size,
                   options={"maxiter": iters, "maxcor": 50, "ftol": 0, "gtol": 1e-14})
    theta = th0.copy()
    theta[free] += res.x[:nfree] * pre
    return theta, res.x[nfree:].reshape(shape), float(np.sqrt(max(res.fun, 0.0)))


def lns(ref, tree, tr, words, w, h, R, B, brot, rounds, vec_count, iters, fracs, refreeze_iters, pfloor, sweeps,
        steps, reps, fit_iters, out, seed=0):
    """大鄰域搜尋：每輪挑 vec_count 個向量放回連續、和 w 一起最佳化，再逐步凍結回格點、
    座標下降；error_2 有變小才收下，否則退回。向量依「角度梯度」的大小加權抽樣。"""
    rng = np.random.default_rng(seed)
    e_best, w = feasibility.error2_floor(problem(ref, words, tree, brot, R, B), w, fit_iters)
    log(f"lns：起點 error_2 = {e_best:.6f}")
    history = [{"round": 0, "e2": e_best}]
    t0 = time.time()
    for k in range(1, rounds + 1):
        theta = words[N:].astype(float)
        U = qat.decode(theta, tr.tree, tr.brot)
        _, gU, _ = tr.model.error2(U, w)
        gth = qat.decode_grad(theta, tr.tree, tr.brot, U, gU)
        stress = np.sum((gth / np.maximum(retrain.amplitude(theta, tr.tree, tr.brot), pfloor)) ** 2, axis=1)
        pick = rng.choice(R * B, size=vec_count, replace=False, p=stress / stress.sum())
        frozen = np.ones(theta.shape, bool)
        frozen[pick] = False
        theta, w_new, e_cont = optimize_free(tr, theta, w, ~frozen, iters, pfloor)
        theta, w_new, _ = freeze(tr, theta, w_new, fracs, "cheap", refreeze_iters, pfloor, frozen)
        cand = words.copy()
        cand[N:] = np.mod(theta, 1 << brot).astype(np.int64)
        cand, w_new, hist = cd_sweeps(ref, tree, cand, w_new, h, R, B, brot, sweeps, steps, 0, reps, fit_iters, None)
        e_new = hist[-1]["e2"]
        kept = e_new < e_best
        log(f"   LNS 第 {k} 輪：{vec_count} 個向量，連續 {e_cont:.6f}，凍結 + cd 後 {e_new:.6f}，"
            f"{'收下' if kept else '退回'}（目前最好 {min(e_new, e_best):.6f}，{time.time() - t0:.0f} 秒）")
        if kept:
            words, w, e_best = cand, w_new, e_new
            if out:
                np.savez(out, theta=words[N:].astype(float), w=w, h=h, brot=brot)
        history.append({"round": k, "e2_continuous": e_cont, "e2_after": e_new, "kept": bool(kept),
                        "e2_best": e_best, "seconds": round(time.time() - t0)})
    return words, w, history


def h1_prime(pb, w, h):
    """h1' = H0 + sum_i z_i u_i u_i^T（同 model.evaluate）。"""
    t = w.sum(axis=1) + h
    z = np.einsum("rbc,rc->rb", w, t).reshape(-1)
    return pb.H0 + (pb.U.T * z) @ pb.U


def onebody_cd(pb, words1, tree, brot, w, h, sweeps=10, steps=(1, 2)):
    """一體 word 的座標下降：讓 V^T diag(配對到的特徵值) V 貼近 h1'（也就是壓低 error_1）。

    二體 word 改了以後 h1' 的特徵向量會變，公開的一體 word 就對不上了。
    改一個一體向量 v -> v'（配對的特徵值 lam 固定）時 D 只多 lam (v' v'^T - v v^T)：
      ||D'||^2 - ||D||^2 = 2 lam (v'^T D v' - v^T D v) + lam^2 (2 - 2 (v . v')^2)
    每輪重新配對。回傳新的一體 word 與 error_1。
    """
    h1 = h1_prime(pb, w, h)
    lam, vec = np.linalg.eigh(h1)
    words1 = words1.copy()
    V = inputs.decode_vectors(words1, tree, brot)
    n = words1.shape[1]
    for _ in range(sweeps):
        rows, cols = linear_sum_assignment(-np.abs(V @ vec))
        matched = np.empty(len(V))
        matched[rows] = lam[cols]
        D = (V.T * matched) @ V - h1
        accepted = 0
        for j in range(len(V)):
            base = words1[j]
            cand = []
            for step in steps:
                for sign in (1, -1):
                    c = np.repeat(base[None, :], n, axis=0)
                    c[np.arange(n), np.arange(n)] += sign * step
                    cand.append(c)
            cand = np.concatenate(cand) % (1 << brot)
            Vc = inputs.decode_vectors(cand, tree, brot)
            v, lj = V[j], matched[j]
            delta = (2 * lj * (np.einsum("kp,pq,kq->k", Vc, D, Vc) - v @ D @ v)
                     + lj**2 * (2 - 2 * (Vc @ v) ** 2))
            k = int(np.argmin(delta))
            if delta[k] < -1e-15:
                D += lj * (np.outer(Vc[k], Vc[k]) - np.outer(v, v))
                V[j], words1[j] = Vc[k], cand[k]
                accepted += 1
        if accepted == 0:
            break
    rows, cols = linear_sum_assignment(-np.abs(V @ vec))
    matched = np.empty(len(V))
    matched[rows] = lam[cols]
    e1 = float(np.linalg.norm((V.T * matched) @ V - h1))
    return words1, V, e1


def refit(ref, tree, words, w, h, R, B, brot, margin=1e-6, rounds=8, iters=400, onebody_rounds=0):
    """格點解的完整 refit（同 feasibility.study）：三道門檻都留 margin，回傳官方指標與餘量。"""
    pb = problem(ref, words, tree, brot, R, B)
    floor, w_floor = feasibility.error2_floor(pb, w, 3000)
    log(f"refit：error_2 谷底 = {floor:.6f}")
    if model.evaluate(pb, w, h, with_grad=False)["error_2"] > fit.ERROR_LIMIT:
        w = w_floor
    targets = fit.Targets(margin)
    words = words.copy()
    for k in range(onebody_rounds):
        # 一體 word 跟著 h1' 的特徵向量走，再 refit（w, h）
        e1_before = model.evaluate(pb, w, h, with_grad=False)["error_1"]
        words[:N], pb.V, e1 = onebody_cd(pb, words[:N], tree, brot, w, h)
        log(f"   第 {k + 1} 次一體 word 座標下降：error_1 {e1_before:.6f} -> {e1:.6f}")
        w, h = fit.refine(pb, w, h, targets, rounds=rounds, iters=iters, log=lambda text: None)
        m = model.evaluate(pb, w, h, with_grad=False)
        log(f"   refine 後：error_1 {m['error_1']:.6f}  error_2 {m['error_2']:.6f}  E_gap {m['E_gap']:.6f}  "
            f"lambda_eff {m['lambda_eff']:.6f}")
    if onebody_rounds == 0:
        w, h = fit.refine(pb, w, h, targets, rounds=rounds, iters=iters, log=lambda text: None)
    w, h = fit.land(pb, w, h, targets, log=lambda text: None)
    metrics = inputs.official_metrics(ref, words, tree, brot, w, h)
    margins = {k: float(v) for k, v in targets.margins(metrics).items()}
    result = {"e2_floor": floor, "lambda_eff": float(metrics["lambda_eff"]), "margins": margins,
              "feasible": bool(min(margins.values()) >= margin / 2)}
    log(f"   官方指標：{json.dumps(result)}")
    return words, w, h, result


def main():
    parser = argparse.ArgumentParser(description="dfthcsos 量化方法（#45）")
    parser.add_argument("mode", choices=["cd", "freeze", "lns", "refit"],
                        help="cd：從 --start 四捨五入後直接座標下降；freeze：從 --start 的連續解逐步凍結，"
                        "再座標下降；lns：從 --start 的格點解做大鄰域搜尋；refit：--start 的格點解完整 refit")
    parser.add_argument("--R", type=int, default=9)
    parser.add_argument("--B", type=int, default=127)
    parser.add_argument("--C", type=int, default=45)
    parser.add_argument("--brot", type=int, default=7)
    parser.add_argument("--start", type=Path, help="起點 npz（theta、w、h）；沒給就用公開 word")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--sweeps", type=int, default=8, help="座標下降的輪數")
    parser.add_argument("--steps", default="1", help="cd：每個 word 試的步長，逗號分隔（例如 1,2,4）")
    parser.add_argument("--pairs", type=int, default=0, help="cd：振幅最大的 k 個角度兩兩 ±1（0 = 不用）")
    parser.add_argument("--reps", type=int, default=1, help="cd：每次拜訪一個位址最多收幾個改動")
    parser.add_argument("--fit-iters", type=int, default=500, help="每輪重擬 w 的 L-BFGS-B 步數")
    parser.add_argument("--fracs", default="0.5,0.7,0.85,0.93,0.97,0.99,1.0", help="freeze：各階段凍結的比例")
    parser.add_argument("--order", choices=["cheap", "sensitive"], default="cheap", help="freeze：凍結順序")
    parser.add_argument("--iters", type=int, default=300, help="freeze：每階段的 L-BFGS-B 步數")
    parser.add_argument("--warm", type=int, default=0, help="freeze：凍結前先擬 w，再讓全部角度連續跑幾步")
    parser.add_argument("--pfloor", type=float, default=0.05, help="freeze：振幅的下限（前置調整）")
    parser.add_argument("--onebody", type=int, default=0, help="refit：一體 word 座標下降 + refine 的次數")
    parser.add_argument("--rounds", type=int, default=10, help="lns：輪數")
    parser.add_argument("--vectors", type=int, default=60, help="lns：每輪放回連續的向量數")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, help="結果附加到這個 JSON lines 檔")
    args = parser.parse_args()
    steps = [int(s) for s in args.steps.split(",")]
    R, B, C, brot = args.R, args.B, args.C, args.brot
    t0 = time.time()
    ref = inputs.read_reference()
    base = feasibility.load_base()
    tree = base[1]
    result = {"mode": args.mode, "shape": [R, B, C, brot], "start": str(args.start)}
    if args.mode == "freeze":
        tr = retrain.Trainer(R, B, C, brot, args.start)
        log(f"freeze ({R},{B},{C},{brot})，順序 {args.order}：起點連續 error_2 = {tr.error2():.6f}")
        theta, w = tr.theta, tr.w
        if args.warm > 0:
            # 暖身：先只擬 w（改過形狀的公開分解 w 還沒擬過），再讓全部角度連續跑 warm 步
            w, e2 = tr.fit_w(theta, iters=1000)
            log(f"   暖身：只擬 w 後 {e2:.6f}")
            theta, w, e2 = optimize_free(tr, theta, w, np.ones(theta.shape, bool), args.warm, args.pfloor)
            log(f"   暖身：連續 {args.warm} 步後 {e2:.6f}")
        theta, w, hist = freeze(tr, theta, w, [float(x) for x in args.fracs.split(",")], args.order,
                                args.iters, args.pfloor)
        words = np.concatenate([tr.words1, np.mod(theta, 1 << brot).astype(np.int64)])
        h = tr.h
        del tr
        result.update({"order": args.order, "freeze": hist})
    else:
        words, w, h = load_start(ref, base, R, B, C, brot, args.start)
    if args.mode == "refit":
        words, w, h, res = refit(ref, tree, words, w, h, R, B, brot, onebody_rounds=args.onebody)
        if args.out:
            np.savez(args.out, theta=words[N:].astype(float), w=w, h=h, brot=brot, words1=words[:N])
        result.update(res)
        if args.json:
            with args.json.open("a") as f:
                f.write(json.dumps(result) + "\n")
        return
    if args.mode == "lns":
        tr = retrain.Trainer(R, B, C, brot, None)
        words, w, hist = lns(ref, tree, tr, words, w, h, R, B, brot, args.rounds, args.vectors, args.iters,
                             [float(x) for x in args.fracs.split(",")], max(args.iters // 3, 30), args.pfloor,
                             args.sweeps, steps, args.reps, args.fit_iters, args.out, args.seed)
        result.update({"vectors": args.vectors, "lns": hist, "seconds": round(time.time() - t0)})
        if args.json:
            with args.json.open("a") as f:
                f.write(json.dumps(result) + "\n")
        return
    words, w, hist = cd_sweeps(ref, tree, words, w, h, R, B, brot, args.sweeps, steps, args.pairs, args.reps,
                               args.fit_iters, args.out, args.seed)
    result.update({"steps": steps, "pairs": args.pairs, "reps": args.reps, "cd": hist,
                   "seconds": round(time.time() - t0)})
    if args.json:
        with args.json.open("a") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
