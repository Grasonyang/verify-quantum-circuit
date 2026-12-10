"""兩份 invsqrt 電路的逐段差異（issue #39）。

把兩份電路的指令對齊（difflib；量測位元的編號 bNNN 先拿掉，因為前面多一個 HMR 後面就全部錯開），
再用 `invsqrt_profile.py --csv` 的逐指令 Toffoli／shot，列出每一塊不同的地方各花多少 Toffoli，
依差距排序。用來找「B 比 A 省的 Toffoli 在哪幾塊」。

用法：
  .venv/bin/python tools/invsqrt_profile.py A.kmb --csv a.csv
  .venv/bin/python tools/invsqrt_profile.py B.kmb --csv b.csv
  .venv/bin/python tools/invsqrt_kmb_diff.py A.kmb a.csv B.kmb b.csv --top 30
  .venv/bin/python tools/invsqrt_kmb_diff.py A.kmb a.csv B.kmb b.csv --show 5   # 印第 5 塊的指令

只讀電路、不模擬；24k 條指令約 10 秒，記憶體 < 200 MB。
"""

import argparse
import csv
import difflib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from invsqrt_profile import load_lines  # noqa: E402

BIT = re.compile(r"\bb\d+\b")


def read_costs(path):
    """profile CSV → 每條指令的 Toffoli／shot（list）。"""
    with open(path) as f:
        return [float(row["toffoli_per_shot"]) for row in csv.DictReader(f)]


def normalize(line):
    """拿掉量測位元編號，只留指令形狀與 qubit。"""
    return BIT.sub("b", line)


def hunks(lines_a, lines_b, context_merge):
    """回傳不同的區塊 [(a0, a1, b0, b1)]；相距不到 context_merge 條的相鄰區塊併成一塊。"""
    sm = difflib.SequenceMatcher(None, [normalize(s) for s in lines_a],
                                 [normalize(s) for s in lines_b], autojunk=False)
    out = []
    for tag, a0, a1, b0, b1 in sm.get_opcodes():
        if tag == "equal":
            continue
        if out and a0 - out[-1][1] <= context_merge and b0 - out[-1][3] <= context_merge:
            out[-1] = (out[-1][0], a1, out[-1][2], b1)
        else:
            out.append((a0, a1, b0, b1))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a")
    p.add_argument("a_csv")
    p.add_argument("b")
    p.add_argument("b_csv")
    p.add_argument("--merge", type=int, default=8, help="相距幾條以內的差異併成一塊（預設 8）")
    p.add_argument("--top", type=int, default=25)
    p.add_argument("--show", type=int, help="印出第幾塊（依排序後的編號）的指令")
    args = p.parse_args()

    _, la = load_lines(args.a)
    _, lb = load_lines(args.b)
    ca, cb = read_costs(args.a_csv), read_costs(args.b_csv)
    assert len(ca) == len(la) and len(cb) == len(lb), "CSV 與電路的指令數不同"

    rows = []
    for a0, a1, b0, b1 in hunks(la, lb, args.merge):
        ta, tb = sum(ca[a0:a1]), sum(cb[b0:b1])
        rows.append((tb - ta, a0, a1, b0, b1, ta, tb))
    rows.sort()
    total = sum(r[0] for r in rows)
    print(f"A：{args.a}  {len(la)} 條，Toffoli {sum(ca):.2f}")
    print(f"B：{args.b}  {len(lb)} 條，Toffoli {sum(cb):.2f}")
    print(f"不同的區塊 {len(rows)} 塊，B−A 合計 {total:+.2f} Toffoli／shot\n")
    print(f"{'#':>3} {'A 範圍':>13} {'B 範圍':>13} {'A 條':>5} {'B 條':>5} {'A Tof':>7} {'B Tof':>7} {'B−A':>7}")
    for i, (d, a0, a1, b0, b1, ta, tb) in enumerate(rows[:args.top]):
        print(f"{i:>3} {a0:>6}-{a1:<6} {b0:>6}-{b1:<6} {a1 - a0:>5} {b1 - b0:>5} {ta:>7.2f} {tb:>7.2f} {d:>+7.2f}")

    if args.show is not None:
        d, a0, a1, b0, b1, ta, tb = rows[args.show]
        pad = 3
        print(f"\n--- 第 {args.show} 塊，A {a0}-{a1}")
        for i in range(max(0, a0 - pad), min(len(la), a1 + pad)):
            mark = " " if i < a0 or i >= a1 else "-"
            print(f"{mark}{i:>6} {ca[i]:6.3f}  {la[i]}")
        print(f"--- B {b0}-{b1}")
        for i in range(max(0, b0 - pad), min(len(lb), b1 + pad)):
            mark = " " if i < b0 or i >= b1 else "+"
            print(f"{mark}{i:>6} {cb[i]:6.3f}  {lb[i]}")


if __name__ == "__main__":
    main()
