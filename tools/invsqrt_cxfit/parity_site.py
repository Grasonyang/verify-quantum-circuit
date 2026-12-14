"""在固定的位置 p，把「幾條線的 XOR」打進目標線 t（kind (b) 的多線版本），全部組合都試。

用在已知有效的位置：e7528f5d 的第 6392 條是 `CX q13 q24`（公開的那個 +65% 編輯），
q24 是主除法的 sub-LSB／進位輸入線。這裡試「q24 再 XOR 上任意 1–3 條線」，等於把 q24 的初值換成別的 XOR。

用法：
  .venv/bin/python tools/invsqrt_cxfit/parity_site.py 電路.kmb --p 6393 --t 24 --max-weight 3 \\
      --out out/invsqrt_cxfit/parity_6393_q24 --workers 4 [--min-x 4096]
"""

import argparse
import itertools
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kind_b as kb  # noqa: E402
from kind_b import G  # noqa: E402
from ksim import OPC, UNIT  # noqa: E402


def work(task):
    p, t, wires = task
    ins = [[OPC["CX"], w, t, -1, -1] if w >= 0 else [OPC["X"], t, -1, -1, -1] for w in wires]
    out = []
    G["seen_s"].clear()
    for inserts in kb.candidates_for(p, t, None, ins=ins):
        r = kb.evaluate(inserts)
        r["wires"] = list(wires)
        if "margin" in r and not r.get("dup"):
            out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("circuit")
    ap.add_argument("--p", type=int, required=True)
    ap.add_argument("--t", type=int, required=True)
    ap.add_argument("--max-weight", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-x", type=int, default=4096)
    args = ap.parse_args()
    args.seed, args.maxd, args.nrep, args.maxcx, args.stop = 1, 2, 2, 8, 0.3
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kb.setup(args.circuit, args)
    m0 = G["m0"]
    others = [-1] + [q for q in range(G["nq"]) if q != args.t]  # -1 = 常數 1（X）
    tasks = [(args.p, args.t, c) for w in range(1, args.max_weight + 1) for c in itertools.combinations(others, w)]
    print(f"位置 {args.p}，目標 q{args.t}，{len(tasks)} 種 XOR 組合", flush=True)
    t0 = time.time()
    rows = []
    best = {"allx": m0, "hybrid": m0}
    with mp.get_context("fork").Pool(args.workers) as pool, open(out / "results.jsonl", "w") as f:
        for n, rs in enumerate(pool.imap_unordered(work, tasks, chunksize=8)):
            for r in rs:
                rows.append(r)
                f.write(json.dumps(r) + "\n")
                kind = "hybrid" if r.get("hybrid") else "allx"
                g = r["margin"]
                if g > best[kind] and g != m0:
                    best[kind] = g
                    print(f"  新最佳（{'只對大 x' if kind == 'hybrid' else '全部 x'}）：餘裕 ×{g / m0:.4f}，"
                          f"少一個 rotation ×{r.get('margin_drop', 0) / m0:.3f}  線 {r['wires']}  {r['inserts']}", flush=True)
                if r.get("margin_drop", -1) > 0.32 * m0:
                    print(f"  少一個 rotation 划算：×{r['margin_drop'] / m0:.3f}  線 {r['wires']}", flush=True)
            if n % 500 == 0:
                f.flush()
                print(f"[{n}/{len(tasks)}] {time.time() - t0:.0f} 秒，通過預篩 {len(rows)}", flush=True)
    changed = [r for r in rows if r["margin"] != m0 and r["margin"] > -1000 * m0]
    for kind in ("allx", "hybrid"):
        sel = sorted((r for r in changed if bool(r.get("hybrid")) == (kind == "hybrid")), key=lambda r: -r["margin"])
        print(f"{'全部 x 都成立' if kind == 'allx' else '只對大 x 成立'}、相位有變的：{len(sel)} 個")
        for r in sel[:12]:
            print(f"   餘裕 ×{r['margin'] / m0:.4f}  少一個 rotation ×{r.get('margin_drop', 0) / m0:.3f}  線 {r['wires']}")
    print(f"基準餘裕 {m0 * UNIT:.4e} 圈；共 {time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    main()
