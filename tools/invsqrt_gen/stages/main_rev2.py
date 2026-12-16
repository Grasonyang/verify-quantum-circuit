"""主除法反算的規則列（真正的產生器版，取代 main_rev.py 的列樣板）。

範圍：e7528f5d 的 [13491, 21122)，13 列 full 列，ctl = q6 .. q35（鏈 main_fwd.CHAIN 上的第 10..22 條）。
（舊的 main_rev.py 範圍 [14060, 21104) 前後各切在列的中間；這裡改成對齊整列，並多收 ctl = q6 那一列。）
每列由 rev_rows.emit_row 產生：列寬 n = len(div)、進位線與優先序 wires、留哪些進位 kept 都是參數。

用法：
  .venv/bin/python tools/invsqrt_gen/stages/main_rev2.py                 # 和原電路逐字比對
  .venv/bin/python tools/invsqrt_gen/stages/main_rev2.py --wires 34 27 22  # 換進位線優先序（變體）
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import main_fwd  # noqa: E402
import main_fwd_tail  # noqa: E402
from parts import count  # noqa: E402
from rev_rows import Seq, emit_row  # noqa: E402

GEN_RANGE = (12689, 21122)
TAIL_RANGE = (12130, 12340)      # 窄列 ctl q31 q0 q1 的反算（q2 q3 兩列 [12340, 12689) 還是原電路）


@dataclass
class Params:
    chain: list = field(default_factory=lambda: list(main_fwd.CHAIN))
    div: list = field(default_factory=lambda: list(range(15, 22)))
    ctl_pos: tuple = tuple(range(10, 23))       # 每列 ctl 在鏈上的位置（反算順序：q6 → q35）
    wires: tuple = (22, 34, 27)                 # 進位線，前面的先用
    kept: tuple | None = None                   # None = 小於 n 的偶數號
    a_first: int = 1134                         # 第一列 A 池起點，每列 + a_step
    a_step: int = -44
    b_first: int = 1737                         # 第一列 B 池起點，每列 + b_step
    b_step: int = 2
    # 比 full 列更低的列（ctlinv q4、ctlcin q5），各自的參數（照原電路）
    low_rows: tuple = ((4, {'wires': (34, 22, 27), 'kept': (3, 5), 'a': 581, 'b': 1731}),
                       (5, {'wires': (34, 22, 27), 'a': 537, 'b': 1735}))


def emit(p: Params | None = None, fbits=None):
    p = p or Params()
    if fbits is None:
        fbits = main_fwd.emit()[1]
    fb = dict(fbits)
    n = len(p.div)
    lines = []
    fp = main_fwd.Params(chain=list(p.chain), div=list(p.div))
    rows = {ctl: (kind, W, dbits) for kind, ctl, W, dbits in main_fwd.plan(fp)}
    for ctl, kw in p.low_rows:
        kind, W, dbits = rows[ctl]
        A, B = Seq(kw['a']), Seq(kw['b'])
        emit_row(lines, ctl, W, dbits, fb[ctl], kw.get('wires', p.wires), kw.get('kept', p.kept), A, B, kind)
    for k, t1 in enumerate(p.ctl_pos):
        ctl = p.chain[t1]
        kind, W, dbits = rows[ctl]
        assert kind == 'full'
        A = Seq(p.a_first + p.a_step * k)
        B = Seq(p.b_first + p.b_step * k)
        a0 = A.n
        emit_row(lines, ctl, W, dbits, fb[ctl], p.wires, p.kept, A, B)
        assert A.n - a0 <= abs(p.a_step), ('A 池重疊', A.n - a0)
    return lines


@dataclass
class TailParams:
    fwd: main_fwd_tail.Params = field(default_factory=main_fwd_tail.Params)
    # 反算順序；每列：進位線優先序、kept、A／B 池起點
    rows: tuple = ((31, {'wires': (22, 34, 27), 'a': 0, 'b': 0}),
                   (0, {'wires': (22, 34, 27), 'a': 0, 'b': 1719}),
                   (1, {'wires': (34, 27), 'kept': (2,), 'a': 603, 'b': 1721}))


def emit_tail(tp: TailParams | None = None):
    """主除法正向尾段（main_fwd_tail）那幾列窄列的反算。和規則列同一個 rev_rows 引擎，
    差別：進位輸入是 D 的一條線或 mux 的目標線（mux 在本體前算、本體後用 HMR 清），
    正向在 CCX 後補 b291 的那個進位，反算前向掃時也補。"""
    from main_fwd_tail import mux_off, mux_on
    tp = tp or TailParams()
    fp = tp.fwd
    _, fbits = main_fwd_tail.emit(fp)
    fb = dict(fbits)
    spec = {r.ctl: r for r in fp.rows}
    C, D = fp.chain, fp.div
    lines = []
    for ctl, kw in tp.rows:
        r = spec[ctl]
        top = C.index(ctl) - 1
        dbits = D[r.k:]
        n = len(dbits)
        W = C[top - n - 1:top + 1]
        zextra = {r.zmaj + 1: fp.zbit} if r.zmaj is not None else None
        mux = None
        if isinstance(r.cin, tuple):
            form, m, s_ = r.cin
            c0 = r.t
            mux = (lambda e, form=form, m=m, s_=s_, c0=c0: mux_on(e, form, ctl, fp.ref, m, s_, c0),
                   lambda e, bit, form=form, m=m, s_=s_, c0=c0: mux_off(e, form, ctl, fp.ref, m, s_, c0, bit))
        else:
            c0 = r.cin
        emit_row(lines, ctl, W, dbits, fb[ctl], kw['wires'], kw.get('kept'), Seq(kw['a']), Seq(kw['b']),
                 'tail', c0, zextra, mux)
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wires', type=int, nargs='+')
    args = ap.parse_args()
    from simlib import load
    _, ops = load()
    p = Params()
    if args.wires:
        p.wires = tuple(args.wires)
    tl = emit_tail()
    a, b = TAIL_RANGE
    print(f'窄列反算 {len(tl)} 條（原 {b - a}），CCX {count(tl)}（原 {count(ops[a:b])}），逐字相同 = {tl == ops[a:b]}')
    if tl != ops[a:b]:
        for i, (x, y) in enumerate(zip(tl, ops[a:b])):
            if x != y:
                print('第一個不同：', a + i, repr(x), repr(y))
                print('原：', ops[a + max(0, i - 4):a + i + 4])
                print('新：', tl[max(0, i - 4):i + 4])
                break
    lines = emit(p)
    a, b = GEN_RANGE
    orig = ops[a:b]
    print(f'主除法反算規則列 {len(lines)} 條（原 {len(orig)}），CCX {count(lines)}（原 {count(orig)}），'
          f'逐字相同 = {lines == orig}')
    if lines != orig:
        for i, (x, y) in enumerate(zip(lines, orig)):
            if x != y:
                print('第一個不同：', a + i, repr(x), repr(y))
                print('前後（原）：', orig[max(0, i - 4):i + 4])
                print('前後（新）：', lines[max(0, i - 4):i + 4])
                break


if __name__ == '__main__':
    main()
