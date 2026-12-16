"""主除法正向的尾段（窄列）產生器：e7528f5d 的 [8701, 9015)，ctl = q3 q2 q1 q0 q31 共 5 列。

接在 main_fwd.py 的規則列（ctl q34..q4）後面。第 j 列 ctl = C[t+1]，丟掉 D 的低 k 位，只加 n = 7-k 位，
視窗 W = C[t-n-1 .. t]（頂端對齊）。進位輸入：
  mux  AND 型近似進位（用被丟掉的 D 低位與 ctl 的 XOR 編碼 ref = q4 算），第一個 MAJ 之後馬上用 HMR 清掉；
  一條線  直接用 D 的某一位（q0 列用 q19、q31 列用 q21）。
其他照原電路的特點（都是參數）：
  zmaj  第幾個 MAJ 在 CCX 之後補一個 `Z out if b291`（小 x 特例用的全域 parity bit）
  topm  TOP 用「少一對 CX」的寫法並在之後 HMR（q3 q2 q1 列）；否則用一般 f_top
  pair  兩條進位線輪流用
mux 有兩種寫法（A：m 併進 s；B：m 併進 ctl、s 反相、t 最後反相），都是 1 個 Toffoli，之後用 HMR + CZ 清。

用法：
  .venv/bin/python tools/invsqrt_gen/stages/main_fwd_tail.py     # 和原電路逐字比對
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main_fwd  # noqa: E402
from parts import Emit, Pool, count, f_top, uncomp  # noqa: E402

GEN_RANGE = (8701, 9015)


@dataclass
class TRow:
    ctl: int
    k: int                 # 丟掉 D 的低 k 位
    cin: object            # ('A', m, s) / ('B', m, s) / 線編號
    pair: tuple
    zmaj: int | None = None
    topm: bool = True
    t: int | None = None   # mux 的目標線


@dataclass
class Params:
    chain: list = field(default_factory=lambda: list(main_fwd.CHAIN))
    div: list = field(default_factory=lambda: list(range(15, 22)))
    ref: int = 4
    zbit: int = 291
    rows: list = field(default_factory=lambda: [
        TRow(3, 2, ('A', 15, 16), (22, 27), None, True, 27),
        TRow(2, 3, ('A', 16, 17), (27, 22), 1, True, 22),
        TRow(1, 4, ('B', 17, 18), (27, 22), 2, True, 22),
        TRow(0, 5, 19, (27, 22), 1, False),
        TRow(31, 7, 21, (27, 22), None, False),
    ])
    bit0: int = 451        # 接著 main_fwd 規則列的 HMR 編號
    mbit0: int = 1709      # mux 清除用的 bit


def mux_on(e, form, ctl, ref, m, s, t):
    e.cx(ref, ctl); e.x(ctl)
    if form == 'A':
        e.cx(m, s); e.ccx(ctl, s, t); e.cx(m, s)
    else:
        e.cx(m, ctl); e.x(s); e.ccx(ctl, s, t); e.x(s); e.cx(m, ctl)
    e.x(ctl); e.cx(ref, ctl)
    if form == 'A':
        e.cx(s, t)
    else:
        e.x(t)


def mux_off(e, form, ctl, ref, m, s, t, bit):
    if form == 'A':
        e.cx(s, t); e.cx(ref, ctl); e.x(ctl); e.cx(m, s)
        e.hmr(t, bit); e.cz_if(ctl, s, bit)
        e.cx(m, s); e.x(ctl); e.cx(ref, ctl)
    else:
        e.x(t); e.cx(ref, ctl); e.x(ctl); e.cx(m, ctl); e.x(s)
        e.hmr(t, bit); e.cz_if(ctl, s, bit)
        e.x(s); e.cx(m, ctl); e.x(ctl); e.cx(ref, ctl)


def maj(e, c, a, b, out, z=None):
    e.cx(c, a); e.cx(c, b); e.ccx(a, b, out)
    if z is not None:
        e.z_if(out, z)
    e.cx(c, b); e.cx(c, a); e.cx(c, out); e.cx(a, b); e.cx(c, b)


def top_m(e, c, a, t):
    e.x(c); e.ccx(c, a, t); e.x(c); e.cx(c, t); e.x(a); e.cx(c, a)


def emit(p: Params | None = None):
    p = p or Params()
    e = Emit()
    bits = Pool([], [p.bit0])
    mbits = Pool([], [p.mbit0])
    C, D = p.chain, p.div
    out_bits = []
    for rw in p.rows:
        t1 = C.index(rw.ctl)
        top = t1 - 1
        dbits = D[rw.k:]
        n = len(dbits)
        W = C[top - n - 1:top + 1]
        uncomp(e, rw.ctl, W)
        mux = isinstance(rw.cin, tuple)
        if mux:
            form, m, s = rw.cin
            mux_on(e, form, rw.ctl, p.ref, m, s, rw.t)
            c = rw.t
        else:
            c = rw.cin
        rb = []
        for i, a in enumerate(dbits):
            out = rw.pair[i % 2]
            maj(e, c, a, W[i], out, p.zbit if rw.zmaj == i else None)
            if i == 0 and mux:
                mux_off(e, form, rw.ctl, p.ref, m, s, rw.t, mbits.take())
            elif i > 0:
                b = bits.take(); e.hmr(c, b); rb.append(b)
            c = out
        if rw.topm:
            top_m(e, c, W[n], W[n + 1])
        else:
            f_top(e, c, W[n], W[n + 1])
        if n:
            b = bits.take(); e.hmr(c, b); rb.append(b)
        uncomp(e, rw.ctl, W)
        out_bits.append((rw.ctl, rb))
    return e.lines, out_bits


def main():
    sys.path.insert(0, str(HERE.parent))
    from simlib import load
    _, ops = load()
    lines, _ = emit()
    a, b = GEN_RANGE
    orig = ops[a:b]
    print(f'主除法正向尾段 {len(lines)} 條（原 {len(orig)}），CCX {count(lines)}（原 {count(orig)}），逐字相同 = {lines == orig}')
    if lines != orig:
        for i, (x, y) in enumerate(zip(lines, orig)):
            if x != y:
                print('第一個不同：', a + i, repr(x), repr(y))
                print('原：', orig[max(0, i - 4):i + 5])
                print('新：', lines[max(0, i - 4):i + 5])
                break


if __name__ == '__main__':
    main()
