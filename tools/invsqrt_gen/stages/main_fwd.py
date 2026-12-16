"""主除法正向的規則列產生器：e7528f5d 的 [6930, 8701)（ctl = q34 一路到 q4，共 17 列）。

鏈 C（低到高）= q24 q29 q25 q31 q0..q14 q26 q23 q30 q35 q34，除數 D = q15..q21（再上面一個隱含的 1）。
第 j 列（ctl = C[t+1]）：
  full    視窗 W = C[t-9..t]，進位輸入 W[0]（第一個 MAJ 後反相），加 7 位 D，TOP 在 W[8]、W[9]
  ctlcin  視窗 W = C[0..t]，進位輸入 = ctl，加 7 位 D
  ctlinv  視窗 W = C[0..t]，進位輸入 = ¬ctl，加 D 的高 6 位
取補數用「CX ctl w; X w」（和 X w; CX ctl w 同一個么正）。
前段 [6442, 6930)（和 u² 交錯）與尾段 [8701, 9015)（mux 進位與量測型 TOP）還沒有產生器，build 時原樣接。
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parts import Emit, Pool, count, f_maj, f_top, uncomp  # noqa: E402

GEN_RANGE = (6930, 8701)
CHAIN = [24, 29, 25, 31] + list(range(0, 15)) + [26, 23, 30, 35, 34]


@dataclass
class Params:
    chain: list = field(default_factory=lambda: list(CHAIN))
    div: list = field(default_factory=lambda: list(range(15, 22)))
    first_ctl: int = 34        # 第一列的 ctl
    last_ctl: int = 4          # 最後一列的 ctl
    pair: tuple = (22, 27)
    bit0: int = 340


def plan(p: Params):
    C, nd = p.chain, len(p.div)
    rows = []
    for t1 in range(C.index(p.first_ctl), C.index(p.last_ctl) - 1, -1):
        t = t1 - 1
        lo = t - (nd + 2)
        if lo >= 0:
            rows.append(('full', C[t1], C[lo:t + 1], list(p.div)))
        elif lo == -1:
            rows.append(('ctlcin', C[t1], C[0:t + 1], list(p.div)))
        elif lo == -2:
            rows.append(('ctlinv', C[t1], C[0:t + 1], list(p.div[1:])))
        else:
            raise ValueError('更窄的尾列還沒做')
    return rows


def emit(p: Params | None = None):
    p = p or Params()
    e = Emit()
    bits = Pool([], [p.bit0])
    rows = plan(p)
    out_bits = []
    for kind, ctl, W, dbits in rows:
        uncomp(e, ctl, W)
        if kind == 'full':
            cin, tgt = W[0], W[1:]
        else:
            cin, tgt = ctl, W
        if kind == 'ctlinv':
            e.x(ctl)
        c = cin
        rb = []
        for i, a in enumerate(dbits):
            out = p.pair[i % 2]
            f_maj(e, c, a, tgt[i], out)
            if i == 0:
                if kind == 'full':
                    e.x(c)
            else:
                b = bits.take(); e.hmr(c, b); rb.append(b)
            c = out
        n = len(dbits)
        f_top(e, c, tgt[n], tgt[n + 1])
        b = bits.take(); e.hmr(c, b); rb.append(b)
        if kind == 'ctlinv':
            e.x(ctl)
        uncomp(e, ctl, W)
        out_bits.append((ctl, rb))
    return e.lines, out_bits


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from simlib import load
    _, ops = load()
    lines, _ = emit()
    a, b = GEN_RANGE
    orig = ops[a:b]
    print(f'主除法正向規則列 {len(lines)} 條（原 {len(orig)}），CCX {count(lines)}（原 {count(orig)}），逐字相同 = {lines == orig}')
    if lines != orig:
        for i, (x, y) in enumerate(zip(lines, orig)):
            if x != y:
                print('第一個不同：', a + i, repr(x), repr(y), orig[max(0, i - 3):i + 4])
                break


if __name__ == '__main__':
    main()
