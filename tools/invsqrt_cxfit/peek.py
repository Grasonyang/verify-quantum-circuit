"""看 kind_b scan 目前的結果（跑到一半也能看）。用法：.venv/bin/python tools/invsqrt_cxfit/peek.py <out 資料夾>"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1])
meta = json.loads((out / "meta.json").read_text())
m0 = meta["m0"]
rows = [json.loads(l) for l in open(out / "results.jsonl")]
rows = [r for r in rows if "margin" in r]
done = len((out / "done.txt").read_text().split())
print(f"chunk {done} / {-(-meta['n_first'] // meta['chunk'])}；通過 {len(rows)} 個")
kind = collections.Counter()
for r in rows:
    g = r["margin"] / m0
    kind["相位全壞" if g < -1e3 else "和基準相同" if g == 1 else "餘裕 < 0" if g < 0 else "0–1 倍" if g < 1 else "> 1 倍"] += 1
print(dict(kind))
by_sig = {}
for r in rows:
    g = r["margin"] / m0
    if g < -1e3 or g == 1:
        continue
    if r["sig"] not in by_sig:
        by_sig[r["sig"]] = r
uniq = sorted(by_sig.values(), key=lambda r: -r["margin"])
print(f"相位函數有變、沒全壞的：{len(uniq)} 種")
for r in uniq[:int(sys.argv[2]) if len(sys.argv) > 2 else 25]:
    print(f"  餘裕 ×{r['margin'] / m0:.4f}  少一個 rotation ×{r.get('margin_drop', 0) / m0:.4f}  {r['inserts']}")
drops = sorted((r for r in rows if r.get("margin_drop", -1) > 0), key=lambda r: -r["margin_drop"])
print(f"少一個 rotation 還過的：{len(drops)} 個")
for r in drops[:10]:
    print(f"  ×{r['margin_drop'] / m0:.4f}  {r['inserts']}")
ps = np.array([r["first"][0] for r in rows])
print("第一刀位置分布：", np.histogram(ps, bins=[0, 876, 2043, 3894, 5631, 6421, 9196, 10577, 11700])[0].tolist())
