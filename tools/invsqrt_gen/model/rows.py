"""把電路的一段指令濃縮成「列」的記號，方便讀出每一列加了什麼。

認得的樣式（照 tools/invsqrt_gen/div2.py 的構造）：
  MAJ(c,a,b→o)   o = MAJ(a,b,c)，b ^= a ^ c        （加法的一個位置，進位放到 o）
  TOP(c,a→t)     t ^= (a | c)，a ^= c ^ 1          （除數最高位固定是 1 的那一位）
  COMP(ctl:w..)  每條 w：X w; CX ctl w             （ctl = 0 時整個視窗反相）
  UNC(ctl:w..)   每條 w：CX ctl w; X w
其餘指令照原樣印出。

用法：uv run python tools/invsqrt_gen/model/rows.py 2100 3940
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simlib import load  # noqa: E402


def parse(s):
    t = s.replace(' q', ' ').split()
    return t


def tok(ops, a, b):
    """回傳 [(起始指令, 記號字串, 結構)]。"""
    P = [parse(s) for s in ops]
    out = []
    i = a

    def is_(j, name, *args):
        if j >= b:
            return False
        t = P[j]
        return t[0] == name and len(t) == 1 + len(args) and all(x is None or t[1 + n] == x for n, x in enumerate(args))

    while i < b:
        t = P[i]
        # MAJ：CX c a; CX c b; CCX a b o; CX c b; CX c a; CX c o; CX a b; CX c b
        if t[0] == 'CX' and len(t) == 3 and i + 7 < b:
            c, aa = t[1], t[2]
            if is_(i + 1, 'CX', c, None) and P[i + 1][0] == 'CX':
                bb = P[i + 1][2]
                if is_(i + 2, 'CCX', aa, bb, None):
                    o = P[i + 2][3]
                    if (is_(i + 3, 'CX', c, bb) and is_(i + 4, 'CX', c, aa) and is_(i + 5, 'CX', c, o)
                            and is_(i + 6, 'CX', aa, bb) and is_(i + 7, 'CX', c, bb)):
                        out.append((i, f'MAJ({c},{aa},{bb}>{o})', ('maj', int(c), int(aa), int(bb), int(o))))
                        i += 8
                        continue
            # TOP：CX c a; X c; CCX c a t; X c; CX c a; CX c t; X a; CX c a
            if is_(i + 1, 'X', c) and is_(i + 2, 'CCX', c, aa, None):
                tt = P[i + 2][3]
                if (is_(i + 3, 'X', c) and is_(i + 4, 'CX', c, aa) and is_(i + 5, 'CX', c, tt)
                        and is_(i + 6, 'X', aa) and is_(i + 7, 'CX', c, aa)):
                    out.append((i, f'TOP({c},{aa}>{tt})', ('top', int(c), int(aa), int(tt))))
                    i += 8
                    continue
        # COMP：X w; CX ctl w（連續）
        if t[0] == 'X' and len(t) == 2 and is_(i + 1, 'CX', None, t[1]):
            ctl = P[i + 1][1]
            ws = []
            j = i
            while is_(j, 'X', None) and len(P[j]) == 2 and is_(j + 1, 'CX', ctl, P[j][1]):
                ws.append(int(P[j][1]))
                j += 2
            if len(ws) >= 2:
                out.append((i, f'COMP({ctl}:{",".join(map(str, ws))})', ('comp', int(ctl), ws)))
                i = j
                continue
        # UNC：CX ctl w; X w（連續）
        if t[0] == 'CX' and len(t) == 3 and is_(i + 1, 'X', t[2]):
            ctl = t[1]
            ws = []
            j = i
            while is_(j, 'CX', ctl, None) and is_(j + 1, 'X', P[j][2]):
                ws.append(int(P[j][2]))
                j += 2
            if len(ws) >= 2:
                out.append((i, f'UNC({ctl}:{",".join(map(str, ws))})', ('unc', int(ctl), ws)))
                i = j
                continue
        out.append((i, ops[i].replace(' q', ' '), None))
        i += 1
    return out


def main():
    a, b = int(sys.argv[1]), int(sys.argv[2])
    _, ops = load()
    line = []
    for i, s, st in tok(ops, a, b):
        if st and st[0] == 'comp':
            if line:
                print('   ', '; '.join(line))
            line = []
            print(f'[{i}] {s}')
        elif st and st[0] == 'unc':
            if line:
                print('   ', '; '.join(line))
            line = []
            print(f'[{i}] {s}')
        else:
            line.append(s)
    if line:
        print('   ', '; '.join(line))


if __name__ == '__main__':
    main()
