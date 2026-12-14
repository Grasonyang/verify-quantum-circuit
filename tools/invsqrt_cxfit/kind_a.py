"""kind (a)：rotation 改作用在「幾條線的 XOR」上，看最小餘裕能不能變大。

做法：
  1. 模擬全部 x，在每個 rotation 作用前把 36 條線都存下來。
  2. 候選特徵 f = 某條線 w、s_j⊕w、w1⊕w2、s_j⊕w1⊕w2（都是那一刻用 CX 免費做得出來的值）。
  3. 篩選：把 f 當成「第 34 個、角度自由」的欄位，只在幾千個最緊的 x 上解 LP，得到餘裕的上界。
     （取代某個 rotation 一定不會比「多加一個」好，所以這個上界對取代也成立。）
  4. 上界有進步的 f：對全部 x 做完整擬合，試「取代第 j 個 rotation」（33 種）與「多加一個」。

用法：
  .venv/bin/python tools/invsqrt_cxfit/kind_a.py 電路.kmb --out out/invsqrt_cxfit/kind_a --workers 12 [--pairs]

結果寫到 <out>/screen.json（每個特徵的上界）與 <out>/full.json（完整擬合）。
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ksim import MAX_X, UNIT, Circuit, Sim, cost  # noqa: E402
from margin import SCALE, fit, gather, solve_lp  # noqa: E402

G = {}  # fork 給 worker 的共用資料


def feature(spec):
    """spec = (j, 是否含 s_j, (線...)) → 位元面。"""
    j, with_site, wires = spec
    f = G["all_sites"][j].copy() if with_site else np.zeros_like(G["all_sites"][0])
    for w in wires:
        f ^= G["dump"][j][w]
    return f


def screen_one(spec):
    """把 f 當第 34 欄，在篩選用的 x 上解 LP；回傳餘裕上界（2^-64 圈）。

    兩層：先只用基準最緊的 x（快）；上界還有進步才用多一點的 x 再算一次。
    """
    f = feature(spec)
    n1 = G["n_tight"]
    col = gather(f[None, :], G["rows"])
    d, m, _ = solve_lp(np.hstack([G["a_rows"][:n1], col[:n1]]), G["e_rows"][:n1], G["t_rows"][:n1])
    if d is None:
        return None
    if m * SCALE < G["thresh"]:
        return m * SCALE
    d, m, _ = solve_lp(np.hstack([G["a_rows"], col]), G["e_rows"], G["t_rows"])
    return None if d is None else m * SCALE


def full_one(task):
    """完整擬合：replace = j'（取代第 j' 個 rotation）或 -1（多加一個）。"""
    spec, replace = task
    f = feature(spec)
    site, theta = G["site"], G["theta"]
    if replace >= 0:
        site2 = site.copy()
        site2[replace] = f
        theta2 = theta.copy()
    else:
        site2 = np.vstack([site, f[None, :]])
        theta2 = np.concatenate([theta, np.zeros(1, dtype=np.uint64)])
    th, m, _ = fit(G["sim"], site2, G["phase"], theta2, start_rows=G["rows"], stop_below=G["thresh"] * 0.98)
    return spec, replace, int(m), [int(t) for t in th]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("circuit")
    ap.add_argument("--out", default="out/invsqrt_cxfit/kind_a")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--pairs", action="store_true", help="也試兩條線的 XOR")
    ap.add_argument("--extra-rows", type=int, default=6000, help="篩選用的 x：最緊的之外再隨機加幾個")
    ap.add_argument("--keep", type=float, default=1.01, help="上界 ≥ 基準 × 這個倍數才做完整擬合")
    ap.add_argument("--drop", type=lambda t: [int(v) for v in t.split(",")], default=[],
                    help="先拿掉這幾個 rotation（編號），再看新特徵能不能補回來；這時 --keep 是相對原本 33 個的餘裕")
    ap.add_argument("--max-full", type=int, default=300)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cir = Circuit.from_file(args.circuit)
    comp = cir.compile()
    sim = Sim(cir.xq)
    rot = comp[3]
    t0 = time.time()
    res = sim.run(comp, seed=1, dump_at=rot)
    res2 = sim.run(comp, seed=2, dump_at=rot)
    nq = res["nq"]
    # 量測結果不同時值會變的線不能用（rotation 的值必須只跟 x 有關）
    stable = np.array([[np.array_equal(res["dump"][j, w], res2["dump"][j, w]) for w in range(nq)]
                       for j in range(len(rot))])  # [rot, wire]
    del res2
    print(f"模擬 {time.time() - t0:.1f} 秒；{len(rot)} 個 rotation × {nq} 條線，"
          f"其中 {int((~stable).sum())} 個值跟量測結果有關（不用）")
    theta, m0, rows = fit(sim, res["site"], res["phase"], res["theta"])
    base_cost = cost(nq, res["toffoli"], res["t"], len(rot), m0)
    print(f"基準：最小餘裕 {m0 * UNIT:.4e} 圈，成本 {base_cost:.3f}")
    n_all = len(rot)
    all_sites = res["site"]
    if args.drop:
        keep_idx = [j for j in range(n_all) if j not in args.drop]
        res["site"] = np.ascontiguousarray(res["site"][keep_idx])
        res["dump_site"] = all_sites
        theta, m_d, rows = fit(sim, res["site"], res["phase"], res["theta"][keep_idx])
        print(f"拿掉 rotation {args.drop} 後：最小餘裕 {m_d * UNIT:.4e} 圈（負的 = 不過）")

    rng = np.random.default_rng(0)
    extra = np.setdiff1d(rng.choice(MAX_X, args.extra_rows, replace=False), rows)
    G.update(n_tight=len(rows), thresh=m0 * args.keep, all_sites=all_sites)
    rows = np.concatenate([rows, extra])  # 前 n_tight 個是基準最緊的 x
    _, _, err = sim.margin(res, theta, want_err=True)
    G.update(sim=sim, site=res["site"], phase=res["phase"], dump=res["dump"], theta=theta, m0=m0, rows=rows,
             a_rows=gather(res["site"], rows), e_rows=err[rows].astype(np.float64) / SCALE,
             t_rows=sim.tol[rows].astype(np.float64) / SCALE)

    # 候選特徵（用內容去重）
    ones = np.full(res["site"].shape[1], np.uint64(2**64 - 1))
    ones[-1] = np.uint64((1 << (MAX_X & 63)) - 1)
    def key_of(plane):  # 只存雜湊，不存整個位元面（不然幾萬個特徵會吃掉好幾 GB）
        return hashlib.blake2b(plane.tobytes(), digest_size=12).digest()

    seen = {key_of(res["site"][j]) for j in range(len(res["site"]))}
    seen |= {key_of(res["site"][j] ^ ones) for j in range(len(res["site"]))}
    seen |= {key_of(np.zeros_like(ones)), key_of(ones)}
    specs = []
    G["all_sites"] = all_sites
    for j in range(n_all):
        ws = [w for w in range(nq) if stable[j, w]]
        combos = [(w,) for w in ws]
        if args.pairs:
            combos += [(a, b) for i, a in enumerate(ws) for b in ws[i + 1:]]
        for wires in combos:
            for with_site in (False, True):
                spec = (j, with_site, wires)
                f = feature(spec)
                key = key_of(f)
                if key in seen or key_of(f ^ ones) in seen:
                    continue
                seen.add(key)
                specs.append(spec)
    print(f"候選特徵 {len(specs)} 個（去重後），篩選用 x {len(rows)} 個")

    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool:
        ubs = pool.map(screen_one, specs, chunksize=16)
    print(f"篩選 {time.time() - t0:.0f} 秒")
    order = sorted(range(len(specs)), key=lambda i: -(ubs[i] or -1e99))
    screen = [{"spec": specs[i], "ub_turns": None if ubs[i] is None else ubs[i] * UNIT,
               "ub_gain": None if ubs[i] is None else ubs[i] / m0} for i in order]
    (out / "screen.json").write_text(json.dumps(screen[:5000]))
    gains = np.array([u / m0 if u else 0 for u in ubs])
    print("上界倍數的分布（多加一欄、只看篩選用的 x）：" +
          "，".join(f"≥{g}: {int((gains >= g).sum())}" for g in (0.1, 0.32, 0.5, 1.001, 1.01, 1.05, 1.1, 1.2, 1.5, 2.0)))
    for s in screen[:15]:
        print(f"   {s['spec']}  上界 ×{s['ub_gain']:.4f}")

    # 完整擬合：上界夠好的特徵
    n_cols = len(res["site"])
    top = [specs[i] for i in order if ubs[i] and ubs[i] >= m0 * args.keep][:args.max_full]
    tasks = [(s, -1) for s in top] + [(s, j) for s in top[:args.max_full // 4] for j in range(n_cols)]
    print(f"完整擬合 {len(tasks)} 個（{len(top)} 個特徵）")
    t0 = time.time()
    results = []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for spec, replace, m, th in pool.imap_unordered(full_one, tasks, chunksize=2):
            n = n_cols + (replace < 0)
            results.append({"spec": spec, "replace": replace, "margin_turns": m * UNIT, "gain": m / m0,
                            "cost": cost(nq, res["toffoli"], res["t"], n, m), "theta": th})
    print(f"完整擬合 {time.time() - t0:.0f} 秒")
    results.sort(key=lambda r: r["cost"])
    (out / "full.json").write_text(json.dumps({"base_margin_turns": m0 * UNIT, "base_cost": base_cost,
                                               "results": results}))
    rep = [r for r in results if r["replace"] >= 0]
    add = [r for r in results if r["replace"] < 0]
    for label, rs in (("取代", rep), ("多加一個", add)):
        if rs:
            b = max(rs, key=lambda r: r["gain"])
            c = min(rs, key=lambda r: r["cost"])
            print(f"[{label}] 最好的餘裕 ×{b['gain']:.4f}（{b['spec']}，取代 {b['replace']}）；"
                  f"最低成本 {c['cost']:.3f}（基準 {base_cost:.3f}）")


if __name__ == "__main__":
    main()
