"""第 3 步：量化後的二體 word → 完整 word 表（含一體 word）→ regauge → 每個 loader 的輸出秩。

  1. 一體 word：h1' 的特徵向量編成角度，照 wire 的奇偶限制捨入，再做保奇偶的一體座標下降；
     和 (w, h) 的 refine 交替兩輪（同 quantize.refit 的 onebody 做法，但完全不用公開的一體 word）。
  2. regauge（精確、免費）：每個 word 的 bit5 xor bit6 改成 0（+64 再把上游的邊取負號），
     向量只差正負號，bit 0 不變，所以 wire 保住；每個 loader 多 5 個 kernel。
  3. 每個 loader 的輸出秩（模掉 bank 與 low 的函數），和 wire 檢查。

用法：
    .venv/bin/python tools/dfthcsos/e2e/finish.py --q out/e2e/s40.npz --out out/e2e/t_s40.npz
輸出 npz：angle_words (1219,75)、tree_edges、W、H2_I（給 build.py 當 refit 起點）、ranks、wires。
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import feasibility  # noqa: E402
import fit  # noqa: E402
import inputs  # noqa: E402
import model  # noqa: E402
import qat  # noqa: E402
import retrain  # noqa: E402
import squant  # noqa: E402

N = inputs.N_ORBITALS
NA = N - 1
log = feasibility.log
BROT = 7  # main 會依輸入檔改


# ---------------- 一體 word ----------------

def round_constrained(theta, sens, comp, chains):
    """每列依鏈的奇偶捨入：每條鏈選加權捨入代價最小的奇偶。"""
    out = np.round(theta)
    for c, ch in enumerate(chains):
        ch = np.array(ch)
        x = theta[:, ch]
        cost = []
        for p in (0, 1):
            q = squant.nearest_with_parity(x, p)
            cost.append(np.sum(sens[:, ch] * (x - q) ** 2, axis=1))
        p = (cost[1] < cost[0]).astype(float)[:, None]
        out[:, ch] = squant.nearest_with_parity(x, p)
    return np.mod(out, 1 << BROT).astype(np.int64)


def onebody_cd_c(h1, words1, tree, comp, chains, sweeps=40, per_row=25):
    """保奇偶的一體座標下降（公式同 quantize.onebody_cd）；每列每輪最多收 per_row 個改動。回傳 words1、error_1。"""
    lam, vec = np.linalg.eigh(h1)
    words1 = words1.copy()
    V = inputs.decode_vectors(words1, tree, BROT)
    n = NA
    free1 = comp < 0

    def best_move(base, v, lj, D):
        def score(cand):
            Vc = inputs.decode_vectors(cand, tree, BROT)
            dl = 2 * lj * (np.einsum("kp,pq,kq->k", Vc, D, Vc) - v @ D @ v) + lj**2 * (2 - 2 * (Vc @ v) ** 2)
            return dl, Vc

        single, ok = [], []
        for step in (1, 2):
            for sign in (1, -1):
                c = np.repeat(base[None, :], n, axis=0)
                c[np.arange(n), np.arange(n)] += sign * step
                single.append(c)
                ok.append(np.ones(n, bool) if step == 2 else free1)
        single = np.concatenate(single) % (1 << BROT)
        ok = np.concatenate(ok)
        dl, Vc = score(single)
        cand, dls, Vcs = [single[ok]], [dl[ok]], [Vc[ok]]
        combo = []
        for ch in chains:
            sg = np.where(dl[np.array(ch)] <= dl[n + np.array(ch)], 1, -1)
            row = base.copy()
            row[ch] += sg
            combo.append(row)
        if combo:
            combo = np.array(combo) % (1 << BROT)
            dl2, Vc2 = score(combo)
            cand.append(combo)
            dls.append(dl2)
            Vcs.append(Vc2)
        cand, dls, Vcs = np.concatenate(cand), np.concatenate(dls), np.concatenate(Vcs)
        k = int(np.argmin(dls))
        return dls[k], cand[k], Vcs[k]

    for _ in range(sweeps):
        rows, cols = linear_sum_assignment(-np.abs(V @ vec))
        matched = np.empty(N)
        matched[rows] = lam[cols]
        D = (V.T * matched) @ V - h1
        accepted = 0
        for j in range(N):
            for _rep in range(per_row):
                v, lj = V[j], matched[j]
                dl, row, vc = best_move(words1[j], v, lj, D)
                if dl >= -1e-15:
                    break
                D += lj * (np.outer(vc, vc) - np.outer(v, v))
                V[j], words1[j] = vc, row
                accepted += 1
        if accepted == 0:
            break
    rows, cols = linear_sum_assignment(-np.abs(V @ vec))
    matched = np.empty(N)
    matched[rows] = lam[cols]
    return words1, float(np.linalg.norm((V.T * matched) @ V - h1))


def h1_prime(pb, w, h):
    t = w.sum(axis=1) + h
    z = np.einsum("rbc,rc->rb", w, t).reshape(-1)
    return pb.H0 + (pb.U.T * z) @ pb.U


def onebody_words(h1, tree, comp, chains, staged=False, fracs=(0.1, 0.25, 0.5, 0.75, 1.0), iters=300):
    """h1' 的特徵向量 → 一體 word。staged：照敏感度分階段捨入，每階段其餘角度對 error_1^2 再最佳化
    （一列配一個特徵值，Λ 固定；梯度 4 Λ V D 經 Givens 樹傳回角度）。只支援無 wire。"""
    from scipy.optimize import minimize
    lam, vec = np.linalg.eigh(h1)
    theta = qat.encode(vec.T, tree, BROT)
    amp = retrain.amplitude(theta, tree, BROT)
    sens = (amp * np.abs(lam)[:, None]) ** 2
    if not staged or chains:
        return round_constrained(theta, sens, comp, chains)
    frozen = np.zeros(theta.shape, bool)

    def fun(x, free, th0):
        th = th0.copy()
        th[free] = x
        V = qat.decode(th, tree, BROT)
        D = (V.T * lam) @ V - h1
        gV = 4 * lam[:, None] * (V @ D)
        g = qat.decode_grad(th, tree, BROT, V, gV)
        return float(np.sum(D * D)), g[free]

    for frac in fracs:
        sc = np.where(frozen, -np.inf, (retrain.amplitude(theta, tree, BROT) * np.abs(lam)[:, None]) ** 2)
        need = int(round(frac * theta.size)) - int(frozen.sum())
        idx = np.argsort(-sc, axis=None)[:max(need, 0)]
        frozen.flat[idx] = True
        theta[frozen] = np.round(theta[frozen])
        free = ~frozen
        if free.any():
            res = minimize(fun, theta[free], args=(free, theta.copy()), jac=True, method="L-BFGS-B",
                           options={"maxiter": iters})
            theta[free] = res.x
        V = qat.decode(np.round(theta) if not free.any() else theta, tree, BROT)
        log(f"      一體分階段捨入 {frac:.2f}：error_1 = {np.linalg.norm((V.T * lam) @ V - h1):.6f}")
    return np.mod(np.round(theta), 1 << BROT).astype(np.int64)


# ---------------- regauge ----------------

def regauge(words, tree):
    """bit6 xor bit5 全部改成 0（ThemBones gauge flip，brot 7；做法同 chem-generators 報告的 regauge.py）。"""
    words = words.copy()
    E = [tuple(map(int, e)) for e in tree]
    made_by = {c: t for t, (p, c) in enumerate(E)}
    out = {}
    for t, (p, c) in enumerate(E):
        out.setdefault(p, []).append(t)
    flips = 0
    for g in range(NA - 1, -1, -1):
        rows = (((words[:, g] >> (BROT - 1)) ^ (words[:, g] >> (BROT - 2))) & 1) == 1
        if not rows.any():
            continue
        flips += int(rows.sum())
        x = E[g][0]
        words[rows, g] = (words[rows, g] + (1 << (BROT - 1))) & ((1 << BROT) - 1)
        neg = [t for t in out.get(x, []) if t < g] + ([made_by[x]] if x in made_by else [])
        for t in neg:
            words[rows, t] = (-words[rows, t]) & ((1 << BROT) - 1)
    return words, flips


# ---------------- 秩 ----------------

def _rank(vecs):
    red, r = {}, 0
    for v in vecs:
        while v:
            hb = v.bit_length()
            if hb in red:
                v ^= red[hb]
            else:
                red[hb] = v
                r += 1
                break
    return r


def _int(bits):
    return int("".join("1" if x else "0" for x in bits[::-1]) or "0", 2)


def loader_ranks(words, J=5):
    """每個 loader 的 delta 位元在「模掉 bank、low 函數」後的 GF(2) 秩（同 loader_synth 的 rank）。"""
    na = words.shape[0]
    a = np.arange(na)
    sep = [_int((a >> 4) == b) for b in range((na + 15) // 16)] + [_int((a & 15) == l) for l in range(16)]
    rs = _rank(sep)
    ranks = []
    for k in range(15):
        new = words[:, J * k:J * k + J]
        prev = words[:, J * (k - 1):J * k] if k else np.zeros_like(new)
        D = new ^ prev
        cols = [_int((D[:, j] >> b) & 1) for j in range(J) for b in range(BROT)]
        ranks.append(_rank(sep + cols) - rs)
    return ranks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=Path, required=True, help="squant.py 的輸出")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=2, help="一體 word 與 (w,h) refine 交替幾輪")
    ap.add_argument("--e2-limit", type=float, default=None,
                    help="診斷用：把 error_2 的目標放寬到這個值，看 error_1、E_gap 能不能過（不能拿去提交）")
    a = ap.parse_args()
    ref = inputs.read_reference()
    with np.load(a.q) as d:
        words2, w, tree = np.array(d["theta"], dtype=np.int64), np.array(d["w"]), np.array(d["tree"])
        wires = [tuple(x) for x in np.array(d["wires"]).reshape(-1, 2)]
        h = np.array(d["h"])
        global BROT
        BROT = int(d["brot"]) if "brot" in d else 7
    R, B, C = w.shape
    comp, chains = squant.components(wires)
    targets = fit.Targets(1e-6)
    if a.e2_limit:
        targets.e2 = a.e2_limit
    words = np.concatenate([np.zeros((N, NA), dtype=np.int64), words2])
    pb = model.Problem(inputs.decode_vectors(words, tree, BROT), R, B, ref["oei"], ref["tei"], ref["S"],
                       ref["beta_1"], ref["electrons"], ref["ecore"])
    for k in range(a.rounds):
        h1 = h1_prime(pb, w, h)
        words1 = onebody_words(h1, tree, comp, chains)
        pb.V = inputs.decode_vectors(words1, tree, BROT)
        e1_round = model.evaluate(pb, w, h, with_grad=False)["error_1"]
        words1, e1 = onebody_cd_c(h1, words1, tree, comp, chains)
        pb.V = inputs.decode_vectors(words1, tree, BROT)
        log(f"第 {k + 1} 輪：一體 word 捨入後 error_1 = {e1_round:.6f}，座標下降後 {e1:.6f}")
        w, h = fit.refine(pb, w, h, targets, rounds=8, iters=400, log=lambda s: None)
        m = model.evaluate(pb, w, h, with_grad=False)
        log(f"   refine：error_1 {m['error_1']:.6f}  error_2 {m['error_2']:.6f}  E_gap {m['E_gap']:.6f}  "
            f"lambda_eff {m['lambda_eff']:.6f}")
    words = np.concatenate([words1, words2])
    ranks_before = loader_ranks(words)
    g, flips = regauge(words, tree)
    v0, v1 = inputs.decode_vectors(words, tree, BROT), inputs.decode_vectors(g, tree, BROT)
    dev = float(np.max(np.minimum(np.abs(v0 - v1).max(1), np.abs(v0 + v1).max(1))))
    viol = squant.check_wires(g, wires)
    ranks = loader_ranks(g)
    w_npz, H2_I = model.to_native(w, h)
    np.savez(a.out, brot=BROT, angle_words=g, tree_edges=tree, W=w_npz, H2_I=H2_I, ranks=np.array(ranks),
             wires=np.array(wires, dtype=np.int64).reshape(-1, 2))
    res = {"q": str(a.q), "wires": len(wires), "regauge_flips": flips, "regauge_max_dev": dev,
           "wire_violations": sum(viol.values()), "ranks_before_regauge": ranks_before, "ranks": ranks,
           "rank_sum": sum(ranks), "metrics_after_refine": {k: float(v) for k, v in m.items() if np.ndim(v) == 0}}
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    log(json.dumps({k: res[k] for k in ("wires", "regauge_flips", "regauge_max_dev", "wire_violations", "ranks",
                                         "rank_sum")}))


if __name__ == "__main__":
    main()
