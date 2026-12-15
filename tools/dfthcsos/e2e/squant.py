"""第 2 步：帶結構的量化（把 loader 想要的 GF(2) 關係當成量化時的限制）。

結構 = 「bit-0 wire」：wire (k, j) 要求每個位址 a 的 bit0(word 5k+j) == bit0(word 5(k-1)+j)，
於是 loader k 的 delta 第 j 個 word 的 bit 0 整欄為 0（kernel），loader 輸出秩少 1。
同一個 j 的 wire 串成鏈，鏈上所有 word 在同一位址奇偶相同。
（bit5 xor bit6 的 kernel 在最後用 regauge 免費做，見 finish.py；regauge 不改 bit 0。）

方法（擴充 quantize.py 的 freeze + 格點座標下降）：
  1. wire 的價格 = sum_a min(s[a,t], s[a,t-5])，s = (角度振幅 * 向量權重)^2（連續起點的敏感度）。
     取最便宜的 n 條 wire（--wires n），或 --wire-list 指定。
  2. freeze：照敏感度由大到小分階段凍結。凍結 (a,t) 時若 t 在鏈 c 上：
     鏈在位址 a 的奇偶還沒定 → 選讓鏈上還沒凍結的 word 加權捨入代價最小的奇偶；
     已經定了 → 捨入到該奇偶最近的整數。其餘沒凍結的角度與 w 再跑 L-BFGS-B。
  3. 座標下降只用保奇偶的移動：任何 word ±2、不在鏈上的 word ±1、整條鏈在同一位址一起 ±1（每個 word 的正負號
     依單獨移動的估計值選）。每輪重擬 w。

用法：
    .venv/bin/python tools/dfthcsos/e2e/squant.py --start out/e2e/start_q6.npz --wires 40 --out out/e2e/s40.npz
輸出 npz：theta（二體整數 word，0..127）、w、h、wires (n,2)、e2（格點上重擬 w 後的 error_2）。
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import feasibility  # noqa: E402
import inputs  # noqa: E402
import quantize  # noqa: E402
import retrain  # noqa: E402

N = inputs.N_ORBITALS
NA = N - 1  # 75 個角度
J = 5
log = feasibility.log


def all_wires():
    return [(k, j) for k in range(1, 15) for j in range(J)]


def components(wires):
    """wire → 每個 word 所屬的鏈編號（-1 = 不在鏈上），以及每條鏈的 word 清單。"""
    parent = list(range(NA))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    linked = set()
    for k, j in wires:
        t, s = 5 * k + j, 5 * (k - 1) + j
        parent[find(t)] = find(s)
        linked |= {t, s}
    roots = sorted({find(t) for t in linked})
    rid = {r: i for i, r in enumerate(roots)}
    comp = np.full(NA, -1, dtype=np.int64)
    for t in linked:
        comp[t] = rid[find(t)]
    chains = [sorted(int(t) for t in np.flatnonzero(comp == c)) for c in range(len(roots))]
    return comp, chains


def sensitivity(theta, w, tree, brot):
    amp = retrain.amplitude(theta, tree, brot)
    wn = np.sqrt(np.sum(w**2, axis=2)).reshape(-1)[:, None]
    return (amp * wn) ** 2


def wire_prices(s):
    return {(k, j): float(np.sum(np.minimum(s[:, 5 * k + j], s[:, 5 * (k - 1) + j]))) for k, j in all_wires()}


def nearest_with_parity(x, p):
    return 2.0 * np.round((x - p) / 2.0) + p


def freeze_c(tr, theta, w, fracs, iters, pfloor, comp, chains, optimize=quantize.optimize_free):
    """帶奇偶限制的逐步凍結（見檔頭第 2 點）。回傳整數 theta、w、每階段紀錄。"""
    theta, w = theta.copy(), w.copy()
    nrow = theta.shape[0]
    frozen = np.zeros(theta.shape, bool)
    par = np.full((nrow, max(len(chains), 1)), -1, dtype=np.int64)
    total = theta.size
    history = []
    t0 = time.time()
    for frac in fracs:
        score = sensitivity(theta, w, tr.tree, tr.brot)
        score_m = np.where(frozen, -np.inf, score)
        need = int(round(frac * total)) - int(frozen.sum())
        order = np.argsort(-score_m, axis=None)[:max(need, 0)]
        forced = 0
        for idx in order:
            a, t = divmod(int(idx), NA)
            c = comp[t]
            x = theta[a, t]
            if c < 0:
                theta[a, t] = np.round(x)
            else:
                if par[a, c] < 0:
                    # 這條鏈在位址 a 的奇偶：讓鏈上還沒凍結的 word 加權捨入代價最小
                    best, best_cost = 0, np.inf
                    for p in (0, 1):
                        cost = 0.0
                        for u in chains[c]:
                            if not frozen[a, u]:
                                d = theta[a, u] - nearest_with_parity(theta[a, u], p)
                                cost += score[a, u] * d * d
                        if cost < best_cost:
                            best, best_cost = p, cost
                    par[a, c] = best
                q = nearest_with_parity(x, par[a, c])
                forced += int(q != np.round(x))
                theta[a, t] = q
            frozen[a, t] = True
        theta, w, e2 = optimize(tr, theta, w, ~frozen, iters, pfloor)
        history.append({"frac": frac, "e2": e2, "forced": forced, "seconds": round(time.time() - t0)})
        log(f"   凍結 {frac:.3f}：error_2 = {e2:.6f}（這階段被迫換奇偶 {forced} 個，{time.time() - t0:.0f} 秒）")
    return np.round(theta), w, history


class CLattice(quantize.Lattice):
    """只用保奇偶移動的格點座標下降（見檔頭第 3 點）。"""

    def setup_chains(self, comp, chains):
        self.comp, self.chains = comp, chains
        self.free1 = comp < 0

    def try_address(self, a, tol=1e-12):
        base = self.words[a]
        n = base.size
        rows, allowed, kinds = [], [], []
        for step in (1, 2):
            for sign in (1, -1):
                cand = np.repeat(base[None, :], n, axis=0)
                cand[np.arange(n), np.arange(n)] += sign * step
                rows.append(cand)
                allowed.append(np.ones(n, bool) if step == 2 else self.free1.copy())
        single = np.concatenate(rows) % (1 << self.brot)
        ok = np.concatenate(allowed)
        Uc = inputs.decode_vectors(single, self.tree, self.brot)
        approx, dP, d, X = self.deltas(a, Uc)
        # 鏈移動：每個 word 的正負號依單獨 ±1 的估計值選
        combo = []
        for ch in self.chains:
            plus, minus = approx[np.array(ch)], approx[n + np.array(ch)]
            sg = np.where(plus <= minus, 1, -1)
            row = base.copy()
            row[ch] += sg
            combo.append(row)
            for i, t in enumerate(ch):
                r2 = row.copy()
                r2[t] -= 2 * sg[i]
                combo.append(r2)
        cand = single[ok]
        parts = [(approx[ok], dP[ok], d[ok], X[ok])]
        if combo:
            combo = np.array(combo) % (1 << self.brot)
            Uc2 = inputs.decode_vectors(combo, self.tree, self.brot)
            parts.append(self.deltas(a, Uc2))
            cand = np.concatenate([cand, combo])
            Uc = np.concatenate([Uc[ok], Uc2])
        else:
            Uc = Uc[ok]
        approx = np.concatenate([p[0] for p in parts])
        dP = np.concatenate([p[1] for p in parts])
        d = np.concatenate([p[2] for p in parts])
        X = np.concatenate([p[3] for p in parts])
        best = np.argsort(approx)[: self.top]
        TdP = self.Ts @ dP[best].T
        exact = approx[best] - 2 * self.K[a, a] * np.einsum("kn,nk->k", dP[best], TdP)
        k = int(np.argmin(exact))
        if exact[k] >= -tol:
            return 0.0
        c = best[k]
        self._apply(a, cand[c], Uc[c], d[c], X[c], TdP[:, k])
        return float(exact[k])


def check_wires(words2, wires):
    """回傳每條 wire 被違反的位址數（應該都是 0）。"""
    return {f"{k},{j}": int(np.sum((words2[:, 5 * k + j] ^ words2[:, 5 * (k - 1) + j]) & 1)) for k, j in wires}


def cd_c(ref, tree, words2, w, R, B, brot, sweeps, reps, fit_iters, comp, chains, out, extra, seed=0):
    zeros1 = np.zeros((N, NA), dtype=np.int64)
    full = np.concatenate([zeros1, words2])
    e2, w = feasibility.error2_floor(quantize.problem(ref, full, tree, brot, R, B), w, fit_iters)
    log(f"cd：起點（重擬 w）error_2 = {e2:.6f}")
    lat = CLattice(*quantize.sym_target(ref), words2, tree, brot, R, B, w, (1, 2), 0)
    lat.setup_chains(comp, chains)
    rng = np.random.default_rng(seed)
    history = [{"sweep": 0, "e2": e2}]
    t0 = time.time()
    for k in range(1, sweeps + 1):
        accepted = 0
        for a in rng.permutation(R * B):
            accepted += lat.visit(int(a), reps)[0]
        full = np.concatenate([zeros1, lat.words])
        e2, w = feasibility.error2_floor(quantize.problem(ref, full, tree, brot, R, B), lat.w, fit_iters)
        lat.set_weights(w)
        log(f"   第 {k} 輪：收下 {accepted} 個改動，重擬 w 後 {e2:.6f}（{time.time() - t0:.0f} 秒）")
        history.append({"sweep": k, "accepted": accepted, "e2": e2, "seconds": round(time.time() - t0)})
        if out:
            np.savez(out, theta=lat.words, w=w, e2=e2, **extra)
        if accepted == 0:
            break
    return lat.words, w, e2, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=Path, help="prep.py 的輸出（連續 theta、w、h、tree）")
    ap.add_argument("--wires", type=int, default=0, help="取最便宜的幾條 bit-0 wire（0..70）")
    ap.add_argument("--wire-list", default=None, help="直接指定 wire，例如 2:0,2:1,3:0（k:j）")
    ap.add_argument("--fracs", default="0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.7,1.0")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--pfloor", type=float, default=0.05)
    ap.add_argument("--sweeps", type=int, default=25)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--fit-iters", type=int, default=500)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-iters", type=int, default=0, help=">0：凍結階段改用 GPU 最佳化（每階段這麼多步）")
    ap.add_argument("--brot", type=int, default=7, help="word 位元數（起點 theta 一律是 7 位元單位）")
    ap.add_argument("--torch", action="store_true", help="凍結階段用 GPU torch L-BFGS（tlbfgs.py，比 --gpu-iters 快）")
    ap.add_argument("--anneal", type=int, default=0, help=">0：改用 GPU 退火（這麼多階段，每階段 --gpu-iters 步）")
    ap.add_argument("--mu0", type=float, default=0.1)
    ap.add_argument("--from-frozen", type=Path, default=None, help="跳過凍結，從這個 *_frozen.npz 直接做座標下降")
    ap.add_argument("--h", type=Path, default=None, help="h 的來源（gates.py 的輸出，H2_I = -h）；預設起點的 h")
    a = ap.parse_args()
    R, B, C, brot = 9, 127, 45, a.brot
    t0 = time.time()
    ref = inputs.read_reference()
    if a.from_frozen:
        # 只做保奇偶座標下降：wire、樹、h 都從凍結檔讀（形狀由 w 決定）
        with np.load(a.from_frozen) as d:
            words2, w = np.array(d["theta"]).astype(np.int64), np.array(d["w"])
            wires = [tuple(int(v) for v in x) for x in np.array(d["wires"]).reshape(-1, 2)]
            tree, h0 = np.array(d["tree"]), np.array(d["h"])
            brot = int(d["brot"]) if "brot" in d else 7
        comp, chains = components(wires)
        extra = {"wires": np.array(wires, dtype=np.int64).reshape(-1, 2), "tree": tree, "h": h0, "brot": brot}
        log(f"從 {a.from_frozen}：wire {len(wires)}，違反 {sum(check_wires(words2, wires).values())}")
        words2, w, e2, hist_c = cd_c(ref, tree, words2, w, R, B, brot, a.sweeps, a.reps, a.fit_iters, comp, chains,
                                     a.out, extra, a.seed)
        viol = check_wires(words2, wires)
        np.savez(a.out, theta=words2, w=w, e2=e2, **extra)
        res = {"from_frozen": str(a.from_frozen), "wires": len(wires), "wire_list": [list(x) for x in wires],
               "e2": e2, "violations": sum(viol.values()), "cd": hist_c, "seconds": round(time.time() - t0)}
        a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
        log(f"完成：wire {len(wires)}，error_2 = {e2:.6f}，違反 {sum(viol.values())}")
        return
    with np.load(a.start) as d:
        theta0, w0, h0, tree = np.array(d["theta"]), np.array(d["w"]), np.array(d["h"]), np.array(d["tree"])
    C = w0.shape[2]
    tr = retrain.Trainer(R, B, C, brot, init=(theta0, w0, h0), ref=ref)
    tr.tree = inputs.check_tree(tree)
    log(f"起點連續 error_2 = {tr.error2():.6f}")
    s = sensitivity(tr.theta, tr.w, tr.tree, brot)
    prices = wire_prices(s)
    if a.wire_list:
        wires = [tuple(int(x) for x in p.split(":")) for p in a.wire_list.split(",")]
    else:
        wires = sorted(prices, key=prices.get)[: a.wires]
    comp, chains = components(wires)
    log(f"wire {len(wires)} 條，鏈 {len(chains)} 條（長度 {[len(c) for c in chains]}），"
        f"估計價格合計 {sum(prices[x] for x in wires):.3e}")
    if a.h:
        with np.load(a.h) as d:
            h0 = np.clip(-np.array(d["H2_I"]), 0, None)
    extra = {"wires": np.array(wires, dtype=np.int64).reshape(-1, 2), "tree": tr.tree, "h": h0, "brot": brot}
    if a.from_frozen:
        with np.load(a.from_frozen) as d:
            theta, w = np.array(d["theta"]).astype(float), np.array(d["w"])
        hist_f = []
        a.gpu_iters = -1
    optimize = quantize.optimize_free
    if a.gpu_iters > 0 and a.torch:
        import tlbfgs
        optimize = tlbfgs.make_optimizer(ref, tr.tree, a.gpu_iters, log=log)
    elif a.gpu_iters > 0:
        import gqat
        optimize = gqat.make_optimizer(ref, tr.tree, a.gpu_iters, log=log)
    if a.anneal > 0 and not a.from_frozen:
        import gqat
        # 每條鏈在每個位址的奇偶：讓鏈上 word 的加權捨入代價最小（連續起點）
        period = np.ones(tr.theta.shape)
        offset = np.zeros(tr.theta.shape)
        for ch in chains:
            ch = np.array(ch)
            x = tr.theta[:, ch]
            cost = [np.sum(s[:, ch] * (x - nearest_with_parity(x, p)) ** 2, axis=1) for p in (0, 1)]
            offset[:, ch] = (cost[1] < cost[0]).astype(float)[:, None]
            period[:, ch] = 2.0
        if a.torch:
            import tlbfgs
            gqat = tlbfgs
        th, w, hist_f = gqat.anneal(ref, tr.tree, brot, tr.theta, tr.w, period, offset, stages=a.anneal,
                                    iters=a.gpu_iters, mu0=a.mu0, log=log)
        theta = offset + period * np.round((th - offset) / period)
        hist_f = hist_f + [{"rounded": True}]
        np.savez(a.out.with_name(a.out.stem + "_frozen.npz"), theta=np.mod(theta, 1 << brot).astype(np.int64), w=w,
                 hist=json.dumps(hist_f), **extra)
        if a.sweeps == 0:
            log("只做退火，結束")
            return
    elif not a.from_frozen:
        theta, w, hist_f = freeze_c(tr, tr.theta, tr.w, [float(x) for x in a.fracs.split(",")], a.iters, a.pfloor,
                                    comp, chains, optimize)
        np.savez(a.out.with_name(a.out.stem + "_frozen.npz"), theta=np.mod(theta, 1 << brot).astype(np.int64), w=w,
                 hist=json.dumps(hist_f), **extra)
        if a.sweeps == 0:
            log("只做凍結，結束")
            return
    words2 = np.mod(theta, 1 << brot).astype(np.int64)
    log(f"凍結完 wire 違反：{sum(check_wires(words2, wires).values())}")
    del tr
    words2, w, e2, hist_c = cd_c(ref, tree, words2, w, R, B, brot, a.sweeps, a.reps, a.fit_iters, comp, chains,
                                 a.out, extra, a.seed)
    viol = check_wires(words2, wires)
    np.savez(a.out, theta=words2, w=w, e2=e2, **extra)
    res = {"start": str(a.start), "wires": len(wires), "wire_list": [list(x) for x in wires],
           "price": sum(prices[x] for x in wires), "e2": e2, "violations": sum(viol.values()),
           "freeze": hist_f, "cd": hist_c, "seconds": round(time.time() - t0)}
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    log(f"完成：wire {len(wires)}，error_2 = {e2:.6f}，違反 {sum(viol.values())}")


if __name__ == "__main__":
    main()
