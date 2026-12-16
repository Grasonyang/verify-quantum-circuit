"""整理 poly_model.py scan 的結果：列出通過的組態、qubit 最少與 Q×C 最小的點（成本都是估計）。

用法：.venv/bin/python tools/invsqrt_poly/model/summarize_scan.py [out/invsqrt_poly/model/scan_main.jsonl]
輸出：螢幕表格，另存 out/invsqrt_poly/model/scan_summary.json（所有通過的組態）。
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out/invsqrt_poly/model/scan_main.jsonl"

rows = []
nfail = nerr = 0
for line in path.read_text().splitlines():
    try:
        d = json.loads(line)
    except json.JSONDecodeError:
        continue
    if "error" in d:
        nerr += 1
        continue
    r = d["result"]
    if r["n_fail"] > 0 or r["min_margin_units"] <= 0 or not r.get("Y_in_half_one", True):
        nfail += 1
        continue
    rows.append(d)


def lab(c):
    fam = ("rows" if c["mul"] == "rows" else "exact") + ("+half" if c["half1"] else "") + ("+twos" if c["twos"] else "")
    return (f"k={c['k']} S={2 ** (c['k'] + 1)} w=({c['w0']},{c['w1']},{c['w2']}) u=({c['u1']},{c['u2']}) "
            f"g=({c['g1']},{c['g2']}) cut={c['cut']} C2共用={c['share2']} {fam}")


def line(d, model):
    c, r = d["config"], d["result"]
    m = r["cost"][model]
    return (f"{lab(c):80s} ratio={r['max_ratio']:.3f} margin={r['min_margin_turn']:.2e} n_rot={r['n_rot']} "
            f"Q={m['Q']} Toff={m['toffoli']} C={m['C']:.0f} Q×C={m['score']:.0f}")


print(f"{path}: 通過 {len(rows)}，失敗 {nfail}，錯誤 {nerr}")
for fam in sorted({(d["config"]["mul"], d["config"]["half1"], d["config"]["twos"], d["config"]["g1"], d["config"]["g2"]) for d in rows}):
    sub = [d for d in rows if (d["config"]["mul"], d["config"]["half1"], d["config"]["twos"], d["config"]["g1"], d["config"]["g2"]) == fam]
    print(f"\n=== 家族 mul={fam[0]} half1={fam[1]} twos={fam[2]} g=({fam[3]},{fam[4]})：通過 {len(sub)} 個")
    for model in ("article", "real", "real_inplace"):
        best_s = sorted(sub, key=lambda d: d["result"]["cost"][model]["score"])[:3]
        best_q = sorted(sub, key=lambda d: (d["result"]["cost"][model]["Q"], d["result"]["cost"][model]["score"]))[:3]
        print(f"  [{model}] Q×C 最小：")
        for d in best_s:
            print("    " + line(d, model))
        print(f"  [{model}] Q 最少：")
        for d in best_q:
            print("    " + line(d, model))
    for k in sorted({d["config"]["k"] for d in sub}):
        ks = [d for d in sub if d["config"]["k"] == k]
        print(f"  k={k}：通過 {len(ks)} 個，最小 ratio {min(d['result']['max_ratio'] for d in ks):.3f}，"
              f"最小 cut {min(d['config']['cut'] for d in ks)}，C2 共用 {sorted({d['config']['share2'] for d in ks})}")

out = ROOT / "out/invsqrt_poly/model/scan_summary.json"
out.write_text(json.dumps([dict(label=lab(d["config"]), config=d["config"],
                                max_ratio=d["result"]["max_ratio"], min_margin_turn=d["result"]["min_margin_turn"],
                                n_rot=d["result"]["n_rot"], rot_toffoli=d["result"]["rot_toffoli"],
                                cost=d["result"]["cost"]) for d in rows], indent=0, ensure_ascii=False))
print(f"\n寫到 {out}")
