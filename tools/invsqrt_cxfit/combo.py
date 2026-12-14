"""多個 kind (b) 編輯合起來能到哪裡：先用「線性放鬆」估上界，再挑幾組實際模擬。

每個編輯 e 單獨套用時，誤差變成 err_e(x) = err_0(x) + δ_e(x)（角度固定在基準）。
假設多個編輯的 δ 可以相加（近似），問題變成：選哪些 e（w_e ∈ {0,1}）加上重調角度，讓最小餘裕最大。
放鬆成 w_e ∈ [0,1] 是一個 LP，它的最佳值是「相加模型」下所有組合的上界。

用法：
  .venv/bin/python tools/invsqrt_cxfit/combo.py relax 電路.kmb <kind_b 的 out 資料夾> [--min-x 4096] [--max-edits 150]
      輸出：上界、每個編輯的權重；<out>/combo_relax.json。
  .venv/bin/python tools/invsqrt_cxfit/combo.py pairs 電路.kmb <kind_b 的 out 資料夾> [--beam 12] [--depth 4]
      兩兩組合 + 貪心往上加，最好的幾組實際模擬；<out>/combo_pairs.json。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kind_b as kb  # noqa: E402
from kind_b import G  # noqa: E402
from ksim import UNIT  # noqa: E402
from margin import SCALE, gather, tightest  # noqa: E402


def load_unique(out, m0, floor=-60.0, allx_only=False):
    """kind_b 的結果：相位函數有變、餘裕沒有壞到離譜的，每種相位函數留一個（插入最少的）。"""
    best = {}
    for line in open(Path(out) / "results.jsonl"):
        r = json.loads(line)
        if "margin" not in r or r.get("dup"):
            continue
        g = r["margin"] / m0
        if g == 1 or g < floor:
            continue
        if allx_only and r.get("hybrid"):
            continue
        n = sum(len(rows) for _, rows in r["inserts"])
        if r["sig"] not in best or n < best[r["sig"]][0]:
            best[r["sig"]] = (n, r)
    return [r for _, r in sorted(best.values(), key=lambda z: -z[1]["margin"])]


def edit_error(inserts):
    """套用一個編輯（小 x 壞掉就用基準值），回傳角度固定在基準時每個 x 的誤差（int64）。"""
    comp, sim = G["comp"], G["sim"]
    ops2 = kb.apply_edit(comp[0], [(p, rows) for p, rows in inserts])
    res = sim.run((ops2, comp[1], comp[2], comp[3], comp[4]), seed=G["seed"])
    if res["nbad"]:
        if (res["bad"] & G["big"]).any():
            return None
        big, base = G["big"], G["base"]
        res["site"] = (res["site"] & big) | (base["site"] & ~big)
        res["phase"] = (res["phase"] & big) | (base["phase"] & ~big)
    _, _, err = sim.margin(res, G["theta0"], want_err=True)
    return err


def relax(args):
    from scipy.optimize import linprog
    args.seed, args.maxd, args.nrep, args.maxcx, args.stop = 1, 2, 3, 6, 0.3
    res = kb.setup(args.circuit, args)
    sim = G["sim"]
    m0 = G["m0"]
    from margin import fit
    theta0, _, rows0 = fit(sim, res["site"], res["phase"], res["theta"])
    G["theta0"] = theta0
    _, _, err0 = sim.margin(res, theta0, want_err=True)
    edits = load_unique(args.results, m0, floor=args.floor, allx_only=args.allx_only)[:args.max_edits]
    print(f"編輯 {len(edits)} 個（單獨的餘裕倍數 {edits[0]['margin'] / m0:.3f} … {edits[-1]['margin'] / m0:.3f}）", flush=True)
    deltas = []
    kept = []
    for r in edits:
        e = edit_error(r["inserts"])
        if e is None:
            continue
        d = (e - err0).astype(np.float32)
        if np.abs(d).max() > 2.0**34:  # 超過 64 個 LSB 的不是「捨入等級」的編輯
            continue
        deltas.append(d)
        kept.append(r)
    delta = np.stack(deltas, axis=1)  # [x, N]
    n_e = delta.shape[1]
    print(f"留下 {n_e} 個；每個編輯改到的 x 比例：中位數 {np.median((delta != 0).mean(axis=0)):.3f}", flush=True)

    tolf = sim.tol.astype(np.float64)
    e0 = err0.astype(np.float64)
    nrot = res["nrot"]
    d = np.zeros(nrot)
    w = np.zeros(n_e)
    active = np.asarray(rows0, dtype=np.int64)
    site = res["site"]
    m_lp = None
    for rnd in range(40):
        # 目前解在全部 x 上的誤差
        cur = e0 + delta @ w
        for j in range(nrot):
            if d[j]:
                cur += d[j] * ((site[j][np.arange(len(cur)) >> 6] >> (np.arange(len(cur)) & 63).astype(np.uint64)) & np.uint64(1))
        mg = tolf - np.abs(cur)
        m_all = mg.min()
        new_active = np.union1d(active, tightest(mg, cur, 2500))
        print(f"  第 {rnd} 輪：active {len(active)}，全部 x 的餘裕 ×{m_all / m0:.4f}"
              + ("" if m_lp is None else f"，LP 上界 ×{m_lp / m0:.4f}"), flush=True)
        if rnd > 0 and (len(new_active) == len(active) or m_all >= m_lp * (1 - 1e-6) - 100):
            break
        active = new_active
        a = np.hstack([gather(site, active), delta[active].astype(np.float64) / SCALE])
        k = len(active)
        c = np.zeros(nrot + n_e + 1)
        c[-1] = -1.0
        ones = np.ones((k, 1))
        a_ub = np.vstack([np.hstack([a, ones]), np.hstack([-a, ones])])
        b_ub = np.concatenate([tolf[active] - e0[active], tolf[active] + e0[active]]) / SCALE
        bounds = [(None, None)] * nrot + [(0, 1)] * n_e + [(None, None)]
        sol = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs-ds")
        if sol.status != 0:
            print("LP 失敗：", sol.message)
            break
        d = sol.x[:nrot] * SCALE
        w = sol.x[nrot:nrot + n_e]
        m_lp = sol.x[-1] * SCALE
    order = np.argsort(-w)
    print(f"線性放鬆的上界：餘裕 ×{m_lp / m0:.4f}（基準 = 1）")
    print("權重最大的編輯：")
    for i in order[:15]:
        if w[i] > 1e-6:
            print(f"   w = {w[i]:.3f}  單獨 ×{kept[i]['margin'] / m0:.3f}  {kept[i]['inserts']}")
    out = {"ub_gain": float(m_lp / m0), "weights": [(float(w[i]), kept[i]["inserts"], kept[i]["margin"] / m0)
                                                      for i in order if w[i] > 1e-6]}
    (Path(args.results) / "combo_relax.json").write_text(json.dumps(out))


def pairs(args):
    """兩兩（再往上貪心加第三、第四個）組合：先用相加模型 + 小 LP 篩，再把最好的幾組實際模擬。"""
    from margin import fit, solve_lp
    args.seed, args.maxd, args.nrep, args.maxcx, args.stop = 1, 2, 3, 6, -1e9
    res = kb.setup(args.circuit, args)
    sim = G["sim"]
    m0 = G["m0"]
    theta0, _, rows0 = fit(sim, res["site"], res["phase"], res["theta"])
    G["theta0"] = theta0
    _, _, err0 = sim.margin(res, theta0, want_err=True)
    edits = load_unique(args.results, m0, floor=args.floor, allx_only=args.allx_only)[:args.max_edits]
    rng = np.random.default_rng(0)
    rows = np.union1d(np.asarray(rows0, dtype=np.int64), rng.choice(len(err0), 6000, replace=False))
    deltas, kept = [], []
    for r in edits:
        e = edit_error(r["inserts"])
        if e is None:
            continue
        d = e - err0
        if np.abs(d).max() > 2**34:
            continue
        # 這個編輯自己最緊的 x 也放進篩選用的 x
        mg = sim.tol.astype(np.float64) - np.abs(e.astype(np.float64))
        rows = np.union1d(rows, np.argpartition(mg, 300)[:300])
        deltas.append(d)
        kept.append(r)
    n_e = len(kept)
    dl = np.stack([d[rows] for d in deltas], axis=1).astype(np.float64) / SCALE
    a = gather(res["site"], rows)
    e_r = err0[rows].astype(np.float64) / SCALE
    t_r = sim.tol[rows].astype(np.float64) / SCALE
    print(f"編輯 {n_e} 個，篩選用 x {len(rows)} 個", flush=True)

    def ub(members):
        dd, m, _ = solve_lp(a, e_r + dl[:, members].sum(axis=1), t_r)
        return -1e30 if dd is None else m * SCALE

    singles = [(ub([i]), (i,)) for i in range(n_e)]
    scored = sorted(singles, reverse=True)
    print("單獨（相加模型的上界）前 5：", [(round(u / m0, 3), s) for u, s in scored[:5]], flush=True)
    level = [(ub([i, j]), (i, j)) for i in range(n_e) for j in range(i + 1, n_e)]
    level.sort(reverse=True)
    print("兩個一組 前 8：", [(round(u / m0, 3), s) for u, s in level[:8]], flush=True)
    best_sets = scored[:5] + level[:args.beam]
    beam = level[:args.beam]
    for depth in range(3, args.depth + 1):
        nxt = {}
        for _, mem in beam:
            for i in range(n_e):
                if i in mem:
                    continue
                key = tuple(sorted(mem + (i,)))
                if key not in nxt:
                    nxt[key] = ub(list(key))
        beam = sorted(((u, k) for k, u in nxt.items()), reverse=True)[:args.beam]
        print(f"{depth} 個一組 前 5：", [(round(u / m0, 3), s) for u, s in beam[:5]], flush=True)
        best_sets += beam[:args.beam]
    # 實際模擬最好的幾組
    best_sets.sort(reverse=True)
    out = []
    for u, mem in best_sets[:args.exact]:
        inserts = [tuple(x) for i in mem for x in kept[i]["inserts"]]
        G["seen_s"].clear()
        r = kb.evaluate([(int(p), rows_) for p, rows_ in inserts])
        g = r.get("margin")
        print(f"  {mem}: 相加模型上界 ×{u / m0:.3f} → 實際 "
              + ("不成立（狀態沒還原）" if g is None else f"×{g / m0:.4f}"
                 + ("（只對大 x）" if r.get("hybrid") else "") + f"，少一個 rotation ×{r.get('margin_drop', 0) / m0:.3f}"),
              flush=True)
        out.append({"members": [kept[i]["inserts"] for i in mem], "ub": u / m0, "result": r})
    (Path(args.results) / "combo_pairs.json").write_text(json.dumps(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("pairs")
    q.add_argument("circuit")
    q.add_argument("results")
    q.add_argument("--min-x", type=int, default=4096)
    q.add_argument("--max-edits", type=int, default=150)
    q.add_argument("--floor", type=float, default=-60.0)
    q.add_argument("--allx-only", action="store_true")
    q.add_argument("--beam", type=int, default=12)
    q.add_argument("--depth", type=int, default=4)
    q.add_argument("--exact", type=int, default=30)
    q.set_defaults(func=pairs)
    r = sub.add_parser("relax")
    r.add_argument("circuit")
    r.add_argument("results")
    r.add_argument("--min-x", type=int, default=4096)
    r.add_argument("--max-edits", type=int, default=150)
    r.add_argument("--floor", type=float, default=-60.0, help="單獨餘裕倍數低於這個的編輯不用")
    r.add_argument("--allx-only", action="store_true", help="只用對全部 x 都成立的編輯")
    r.set_defaults(func=relax)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
