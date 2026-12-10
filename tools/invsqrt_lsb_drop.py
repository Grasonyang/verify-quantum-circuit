"""試著把 Entangled 39q（68eb8c13）對 ThemBones（c639a045）的逐列改寫搬到別的 invsqrt 電路（issue #39）。

Entangled 的改寫：除法每一列（ping-pong 兩個 ancilla 的進位鏈）原本最低位是
「cin = c，(s3, a) 一對」，要 1 個 Toffoli 算 MAJ(c, s3, a)。改寫後整列往上移一位：
不用 s3，a 直接當 cin，c 不再補數。每列少 1 個 Toffoli 與 1 個 HMR。
這不是等價改寫（除數少了最低位 s3），要靠誤差預算吸收。

結論（#39）：只改列不夠。在 19ac00a3 上就算只改 1 列，也有 92 萬個 x 超過容許、LP 重擬角度也救不回來；
Entangled 另外改了上游（開根號餘數那段改用 s3 當 cin）與下游（HO 段 q15→q16、多 1 個 Toffoli），
是換參數重新產生的設計，不是局部改寫。這個工具留著當可重現的反例。

這個工具只做「正向」那一半（可以先看精度夠不夠）：
  rows    列出指定範圍內可以改的列（bit0 區塊）
  forward 改寫指定範圍內的列，刪掉被拿掉的 HMR 的所有條件指令（BIT_INVERT／Z … if b），
          可用 --cut 只留前 N 條指令（看 rotation 前的狀態用）

列的形狀（19ac00a3 的 4185–4256）：
  補數：   X c; CX sg c; X a; CX sg a; …       （或 CX sg c; X c 的順序）
  bit0：   CX c s3; CX c a; CCX s3 a t; CX c a; CX c s3; CX c t; CX s3 a; CX c a; X c
  bit1：   CX t s4; CX t b; CCX s4 b t2; CX t b; CX t s4; CX t t2; CX s4 b; CX t b; HMR t bK
  …
  反補數： CX sg c; X c; CX sg a; X a; …
改寫後：
  補數：   （拿掉 c 那一對）
  bit1：   CX a s4; CX a b; CCX s4 b t2; CX a b; CX a s4; CX a t2; CX s4 b; CX a b; X a
  反補數： （拿掉 c 那一對）

用法：
  .venv/bin/python tools/invsqrt_lsb_drop.py rows 電路.kmb 4100:5200
  .venv/bin/python tools/invsqrt_lsb_drop.py forward 電路.kmb 新.kmb 4100:5200 7000:8700 [--cut 11620] [--x-on c]
  # 再用 invsqrt_angle_fit.py collect／report 看全部 x 的誤差
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from invsqrt_angle_fit import is_declaration, read_kmx_lines, write_circuit  # noqa: E402


def ops(line):
    return line.split()


def match_bit0(body, i, s3):
    """body[i] 開始是不是 bit0 + bit1 區塊；是的話回傳 dict（c, a, t, s4, b, t2, hmr 位元）。"""
    if i + 18 > len(body):
        return None
    w = [ops(body[i + k]) for k in range(18)]
    if not (w[0][0] == "CX" and len(w[0]) == 3 and w[0][2] == s3):
        return None
    if not (w[1][0] == "CX" and len(w[1]) == 3):
        return None
    c, a = w[0][1], w[1][2]
    t = w[2][3] if w[2][0] == "CCX" else None
    want0 = [["CX", c, s3], ["CX", c, a], ["CCX", s3, a, t], ["CX", c, a], ["CX", c, s3],
             ["CX", c, t], ["CX", s3, a], ["CX", c, a], ["X", c]]
    if w[:9] != want0:
        return None
    s4, b = w[9][2], w[10][2]
    t2 = w[11][3] if w[11][0] == "CCX" else None
    want1 = [["CX", t, s4], ["CX", t, b], ["CCX", s4, b, t2], ["CX", t, b], ["CX", t, s4],
             ["CX", t, t2], ["CX", s4, b], ["CX", t, b]]
    if w[9:17] != want1 or w[17][:2] != ["HMR", t]:
        return None
    return {"c": c, "a": a, "t": t, "s4": s4, "b": b, "t2": t2, "hmr": w[17][2]}


def find_pair(body, start, stop, step, c):
    """在 [start, stop) 往 step 方向找「X c」與「CX sg c」相鄰的一對，回傳 (兩行的位置, sg)。"""
    i = start
    while (i < stop) if step > 0 else (i > stop):
        o = ops(body[i])
        if o == ["X", c]:
            for j in (i - 1, i + 1):
                if 0 <= j < len(body):
                    p = ops(body[j])
                    if p[0] == "CX" and len(p) == 3 and p[2] == c:
                        return sorted((i, j)), p[1]
        i += step
    return None, None


def find_rows(body, lo, hi, s3):
    rows = []
    for i in range(lo, hi):
        m = match_bit0(body, i, s3)
        if not m:
            continue
        # 補數那一對在 bit0 前面（往回找 40 行內）；反補數在列尾之後（往後找 200 行內）
        pre, sg = find_pair(body, i - 1, max(i - 40, 0), -1, m["c"])
        post = None
        if pre:
            j = i + 18
            while j < min(i + 200, len(body)):
                o = ops(body[j])
                if o == ["CX", sg, m["c"]] and (ops(body[j + 1]) == ["X", m["c"]] or ops(body[j - 1]) == ["X", m["c"]]):
                    post = sorted((j, j + 1)) if ops(body[j + 1]) == ["X", m["c"]] else sorted((j - 1, j))
                    break
                j += 1
        m.update(start=i, pre=pre, post=post, sg=sg)
        rows.append(m)
    return rows


def parse_ranges(texts):
    return [tuple(int(v) for v in t.split(":")) for t in texts]


def rewrite_forward(body, ranges, s3, x_on="a"):
    """回傳 (新 body, 改了幾列, 拿掉的 HMR 位元)。

    x_on：原本 bit0 結尾的「X c」改放在哪：a（Entangled 的做法）、c（保留在 c）、none、both。
    """
    rows = [r for lo, hi in ranges for r in find_rows(body, lo, hi, s3)]
    drop = set()
    replace = {}
    removed_bits = []
    for r in rows:
        if not (r["pre"] and r["post"]):
            print(f"  跳過 {r['start']}：找不到 c={r['c']} 的補數／反補數", file=sys.stderr)
            continue
        a, s4, b, t2 = r["a"], r["s4"], r["b"], r["t2"]
        new = [f"CX {a} {s4}", f"CX {a} {b}", f"CCX {s4} {b} {t2}", f"CX {a} {b}", f"CX {a} {s4}",
               f"CX {a} {t2}", f"CX {s4} {b}", f"CX {a} {b}"]
        if x_on in ("a", "both"):
            new.append(f"X {a}")
        if x_on in ("c", "both"):
            new.append(f"X {r['c']}")
        replace[r["start"]] = new
        drop.update(range(r["start"] + 1, r["start"] + 18))
        drop.update(r["pre"])
        drop.update(r["post"])
        removed_bits.append(r["hmr"])
    bits = set(removed_bits)
    out = []
    for i, line in enumerate(body):
        if i in replace:
            out.extend(replace[i])
        elif i in drop:
            continue
        else:
            m = re.search(r" if (b\d+)$", line)
            if m and m.group(1) in bits:
                continue  # 那個 HMR 不存在了，當成量到 0
            out.append(line)
    return out, len(replace), removed_bits


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows")
    r.add_argument("circuit")
    r.add_argument("ranges", nargs="+", help="指令範圍 A:B（body 編號，和 invsqrt_profile.py 一樣）")
    r.add_argument("--s3", default="q15", help="除數最低位所在的 qubit（預設 q15）")
    f = sub.add_parser("forward")
    f.add_argument("circuit")
    f.add_argument("out")
    f.add_argument("ranges", nargs="+")
    f.add_argument("--s3", default="q15")
    f.add_argument("--cut", type=int, help="只留前 N 條指令（原電路的 body 編號）")
    f.add_argument("--x-on", default="a", choices=["a", "c", "none", "both"], help="bit0 的 X 放哪（預設 a）")
    args = p.parse_args()

    lines = read_kmx_lines(args.circuit)
    decl = [x for x in lines if is_declaration(x)]
    body = [x for x in lines if not is_declaration(x)]
    ranges = parse_ranges(args.ranges)

    if args.cmd == "rows":
        for lo, hi in ranges:
            for row in find_rows(body, lo, hi, args.s3):
                print(f"{row['start']:>6}  c={row['c']:<4} a={row['a']:<4} t={row['t']:<4} sg={row['sg']}  "
                      f"補數 {row['pre']}  反補數 {row['post']}  HMR {row['hmr']}")
        return

    if args.cut:
        body = body[:args.cut]
    new_body, n, bits = rewrite_forward(body, ranges, args.s3, args.x_on)
    print(f"改了 {n} 列，少 {n} 個 CCX、{len(bits)} 個 HMR；指令 {len(body)} → {len(new_body)}")
    write_circuit(decl + new_body, args.out)


if __name__ == "__main__":
    main()
