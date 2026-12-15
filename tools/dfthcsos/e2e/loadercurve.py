"""loader 那一半的曲線：在一張已 regauge 的自製 word 表上，直接把 bit 0 改成滿足最便宜的 n 條 wire
（不管誤差，只看 loader），算每個 loader 的秩，之後用 compile_tri.py 編。

用法：
    .venv/bin/python tools/dfthcsos/e2e/loadercurve.py --table out/e2e/b0cpu/table.npz --start out/e2e/start_q6.npz \
        --wires 20,40,60 --out-prefix out/e2e/lc
寫出 <prefix>_w<n>.npz（angle_words、tree_edges，給 compile_tri.py）。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import finish  # noqa: E402
import squant  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", type=Path, required=True)
    ap.add_argument("--start", type=Path, required=True)
    ap.add_argument("--wires", default="20,40,60")
    ap.add_argument("--out-prefix", required=True)
    a = ap.parse_args()
    with np.load(a.table) as d:
        words, tree = np.array(d["angle_words"]), np.array(d["tree_edges"])
    with np.load(a.start) as d:
        s = squant.sensitivity(d["theta"], d["w"], d["tree"], 7)
    prices = squant.wire_prices(s)
    order = sorted(prices, key=prices.get)
    for n in [int(x) for x in a.wires.split(",")]:
        g = words.copy()
        for k, j in sorted(order[:n]):  # 依 k 由小到大：word 5k+j 的 bit 0 抄 word 5(k-1)+j
            t, p = 5 * k + j, 5 * (k - 1) + j
            g[:, t] = (g[:, t] & ~1) | (g[:, p] & 1)
        ranks = finish.loader_ranks(g)
        np.savez(f"{a.out_prefix}_w{n}.npz", angle_words=g, tree_edges=tree)
        print(json.dumps({"wires": n, "ranks": ranks, "rank_sum": sum(ranks),
                          "violations": sum(squant.check_wires(g, order[:n]).values())}))


if __name__ == "__main__":
    main()
