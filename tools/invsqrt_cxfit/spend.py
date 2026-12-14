"""花掉餘裕：成對刪 Toffoli（前半段一個 CCX + 後半段把它算回去／反算的 CCX），看還過不過、成本多少。

對前半段每個無條件的 CCX i：
  1. 取樣同步跑「原本」與「跳過 i」；之後每遇到一個 CCX，如果跳過它能讓兩份狀態回到一樣，就一起跳過。
     跑到結尾兩份狀態相同 = 一組候選刪除。
  2. 候選對全部 x 模擬（x 還原、scratch 歸零），重解角度 LP，算官方成本。
     也算「再拿掉角度最小的 rotation」的版本。

用法：
  .venv/bin/python tools/invsqrt_cxfit/spend.py 電路.kmb --out out/invsqrt_cxfit/spend --workers 8
結果：<out>/results.jsonl（一行一組），最後印出成本最低的幾組。
"""

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kind_b as kb  # noqa: E402
from kind_b import G  # noqa: E402
from ksim import OPC, UNIT, cost  # noqa: E402
from margin import fit  # noqa: E402


def evaluate_deletion(deleted):
    """刪掉 deleted 這些指令後：全 x 驗證 + LP。"""
    comp, sim = G["comp"], G["sim"]
    ops2 = np.ascontiguousarray(np.delete(comp[0], deleted, axis=0))
    comp2 = (ops2, comp[1], comp[2], comp[3], comp[4])
    res = sim.run(comp2, seed=G["seed"], early=G["min_x"] == 0)
    out = {"deleted": [int(v) for v in deleted], "nbad": res["nbad"]}
    if res["nbad"]:
        if G["min_x"] == 0 or (res["bad"] & G["big"]).any():
            return out
        out["hybrid"] = True  # 只有小 x 壞掉：小 x 用基準值評估（見 kind_b）
        big, base = G["big"], G["base"]
        res["site"] = (res["site"] & big) | (base["site"] & ~big)
        res["phase"] = (res["phase"] & big) | (base["phase"] & ~big)
    out["toffoli"] = res["toffoli"]
    out["d_toffoli"] = res["toffoli"] - G["base"]["toffoli"]
    th, m, _ = fit(sim, res["site"], res["phase"], res["theta"], start_rows=G["rows0"], stop_below=G["m0"] * 0.02)
    out["margin"] = int(m)
    nq, t, nrot = G["nq"], res["t"], res["nrot"]
    out["cost"] = cost(nq, res["toffoli"], t, nrot, m)
    if m > 0:
        out["theta"] = [int(v) for v in th]
    if m > -(1 << 60):
        keep = G["keep_drop"]
        th2, m2, _ = fit(sim, res["site"][keep], res["phase"], res["theta"][keep], start_rows=G["rows_drop"],
                         stop_below=G["m0"] * 0.02)
        out["margin_drop"] = int(m2)
        out["cost_drop"] = cost(nq, res["toffoli"], t, nrot - 1, m2)
        if m2 > 0:
            out["theta_drop"] = [int(v) for v in th2]
    return out


def work_pair(i):
    """暴力配對：刪前半段的 CCX i 和後面任一個 CCX j，取樣上 x 還原、scratch 歸零的就是候選。"""
    comp, sim_s = G["comp"], G["sim_s"]
    ops = comp[0]
    out = []
    for j in G["later_ccx"]:
        if j <= i:
            continue
        ops2 = np.ascontiguousarray(np.delete(ops, [i, j], axis=0))
        rs = sim_s.run((ops2, comp[1], comp[2], comp[3], comp[4]), seed=G["seed"], early=True)
        if rs["nbad"] == 0:
            r = {"first": int(i), "sample_deleted": [int(i), int(j)], "end_diff": 0}
            r.update(evaluate_deletion([i, j]))
            out.append(r)
    return out


def work(i):
    deleted, end = G["sim_s"].track_del(G["comp"], i)
    r = {"first": int(i), "sample_deleted": deleted, "end_diff": end}
    if end == 0:
        r.update(evaluate_deletion(deleted))
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("circuit")
    ap.add_argument("--out", default="out/invsqrt_cxfit/spend")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lo", type=int, default=0)
    ap.add_argument("--hi", type=int, default=-1, help="預設 = 最後一個 rotation")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pairs", action="store_true", help="暴力試所有 (前半段 CCX, 後面的 CCX) 配對")
    ap.add_argument("--min-x", type=int, default=0, help="> 0：只要求 x ≥ min_x 成立（小 x 用基準值）")
    args = ap.parse_args()
    args.maxd, args.nrep, args.maxcx, args.stop = 2, 3, 6, 0.3
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = kb.setup(args.circuit, args)
    comp = G["comp"]
    ops = comp[0]
    hi = int(G["rot"][-1]) if args.hi < 0 else args.hi
    depth = G["meta"][2]
    firsts = [k for k in range(args.lo, hi) if ops[k][0] == OPC["CCX"] and depth[k] == 0 and ops[k][4] < 0]
    base_cost = cost(G["nq"], res["toffoli"], res["t"], res["nrot"], G["m0"])
    print(f"基準成本 {base_cost:.3f}（Toffoli {res['toffoli']:.4f}，餘裕 {G['m0'] * UNIT:.4e}）；"
          f"前半段無條件 CCX {len(firsts)} 個", flush=True)
    t0 = time.time()
    rows = []
    G["later_ccx"] = [k for k in range(len(ops)) if ops[k][0] == OPC["CCX"] and k > int(G["rot"][0])]
    with mp.get_context("fork").Pool(args.workers) as pool, open(out / "results.jsonl", "w") as f:
        if args.pairs:
            for rs in pool.imap_unordered(work_pair, firsts, chunksize=2):
                for r in rs:
                    rows.append(r)
                    f.write(json.dumps(r) + "\n")
                f.flush()
        else:
            for r in pool.imap_unordered(work, firsts, chunksize=4):
                rows.append(r)
                f.write(json.dumps(r) + "\n")
    closed = [r for r in rows if r["end_diff"] == 0]
    valid = [r for r in closed if r.get("nbad") == 0 or r.get("hybrid")]
    ok = [r for r in valid if r.get("margin", -1) > 0 or r.get("margin_drop", -1) > 0]
    print(f"{time.time() - t0:.0f} 秒：狀態能回到原本的 {len(closed)} 組，全 x 通過 {len(valid)} 組，"
          f"相位也在容許內的 {len(ok)} 組")
    for r in valid:
        r["best_cost"] = min(r.get("cost", float("inf")), r.get("cost_drop", float("inf")))
    valid.sort(key=lambda r: (r["best_cost"], -r.get("margin", 0)))
    for r in valid[:25]:
        print(f"  {'[只對大 x]' if r.get('hybrid') else ''}刪 {r['deleted']}  ΔToffoli {r['d_toffoli']:+.3f}  餘裕 ×{r['margin'] / G['m0']:.4f}"
              f"  成本 {r.get('cost', float('inf')):.3f}（Δ {r['best_cost'] - base_cost:+.3f}）"
              f"  少一個 rotation：×{r.get('margin_drop', 0) / G['m0']:.4f}")
    (out / "summary.json").write_text(json.dumps({"base_cost": base_cost, "m0": G["m0"], "n_first": len(firsts),
                                                  "closed": len(closed), "valid": len(valid), "ok": len(ok)}))


if __name__ == "__main__":
    main()
