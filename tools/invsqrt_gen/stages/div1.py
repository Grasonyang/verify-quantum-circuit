"""invsqrt 36 qubit 電路（e7528f5d）的 DIV1 階段產生器：正向 [2103, 3940)、反算 [29549, 33238)。

DIV1 接在開根號後面：除數 D = q11..q21（上面再一個隱含的 1），鏈 C 由低到高 = q27 q23 q29 q25 q31 q0..q12。
第 r 列（r = 1..15）：視窗頂端 top = len(C)-1-r，ctl = C[top+1]，加 n_r 位除數（D 的最高 n_r 位），
視窗 = C[top-n_r-1 .. top]。列寬 n_r = 9 9 10 10 11 10 9 8 7 6 5 4 3 2 1：前五列除數一路變寬（開根號的根位元接進來），
之後從低位一位一位丟掉，進位輸入改用 AND 型的近似進位（mux），最後一列直接用 D 的一條線。
一列的零件和 DIV2 一樣：COMP → 反相存的除數位翻回來 → MAJ 串（進位立刻 HMR）→ TOP → 翻回 → UNCOMP。

反算目前做到：第 10..6 列 [30559, 31930)（emit_reverse_mid）、第 2、1 列 [32790, 33238)（emit_reverse_low）；
邊界段 [29549, 30559) 與第 5..3 列 [31930, 32790) 還是原電路。

用法：
  uv run python tools/invsqrt_gen/stages/div1.py        # 和原電路逐字比對
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parts import Emit, Pool, comp, count, f_maj, f_top, mux_in, mux_out, uncomp, xall  # noqa: E402

FWD_RANGE = (2103, 3940)
REV_RANGE = (29549, 33238)

# mux 規格：(m, s, b, xs, xt, ref_into_ctl)；t ^= (ctl^ref)(s^m) ^ b
MUX = {
    5: (9, 10, 9, False, True, True),
    **{r: (r + 5, r + 4, r + 4, r == 10, r <= 10, True) for r in range(6, 14)},
    14: (19, 18, 18, False, False, False),
}


@dataclass
class Params:
    chain: list = field(default_factory=lambda: [27, 23, 29, 25, 31] + list(range(0, 13)))
    div: list = field(default_factory=lambda: list(range(11, 22)))
    widths: list = field(default_factory=lambda: [9, 9, 10, 10, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1])
    inv: tuple = (11, 12, 13, 14)          # 這段期間反相存放的線（列內先翻回來）
    ref: int = 9                           # mux 的 ctl 參考線（ctl 以 XOR 編碼存放）
    and_wire: int = 22
    # 進位輸入：'ctl'、'and'、或一條線
    cin: dict = field(default_factory=lambda: {1: 12, 2: 12, 3: 11, 4: 'ctl', **{r: 'and' for r in range(5, 15)}, 15: 20})
    mux: dict = field(default_factory=lambda: dict(MUX))
    carry: dict = field(default_factory=lambda: {
        1: (29, 23), 2: (27, 22), 3: (22, 24), 4: (24, 22), 5: (24, 34), 6: (24, 34), 7: (34, 24), 8: (34, 24),
        9: (24, 34), 10: (24, 34), 11: (34, 24), 12: (34, 24), 13: (24, 34), 14: (24, 34), 15: (22, 22)})
    # 列與列之間只用 X／CX 的初始化（新接上鏈的低位線）
    pre: list = field(default_factory=lambda: ['X q25'])
    glue: dict = field(default_factory=lambda: {
        1: ['X q29', 'X q23', 'CX q12 q31', 'CX q11 q31'],
        2: ['X q27', 'CX q11 q29', 'CX q10 q29'],
        3: ['X q27', 'CX q10 q27', 'CX q9 q27', 'X q23', 'CX q11 q23', 'CX q9 q23']})
    drop: list = field(default_factory=lambda: [(27, 142), (23, 143)])     # 最後丟掉的低位線
    post_bit: int = 144
    carry_bits: int = 38
    and_bits: int = 1674


@dataclass
class Row:
    r: int
    ctl: int
    W: list
    dbits: list
    cin: object
    pair: tuple
    bits: list = None


def plan(p: Params):
    C, D = p.chain, p.div
    rows = []
    for r, n in enumerate(p.widths, 1):
        top = len(C) - 1 - r
        ctl = C[top + 1]
        lo = top - n - 1
        assert lo >= 0, r
        cin = p.cin[r]
        rows.append(Row(r, ctl, C[lo:top + 1], D[len(D) - n:], ctl if cin == 'ctl' else cin, p.carry[r]))
    return rows


def emit_forward(p: Params | None = None):
    p = p or Params()
    e = Emit()
    bits = Pool([], [p.carry_bits])
    abits = Pool([], [p.and_bits])
    rows = plan(p)
    e.lines += p.pre
    held = None      # 目前 and_wire 上的 mux（列號）
    for rd in rows:
        W, ctl, n = rd.W, rd.ctl, len(rd.dbits)
        if held is not None:
            m, s, b, xs, xt, ric = p.mux[held]
            mux_out(e, rows[held - 1].ctl, p.ref, m, s, b, p.and_wire, abits.take(), xs, xt, ric)
            held = None
        if rd.cin == 'and':
            m, s, b, xs, xt, ric = p.mux[rd.r]
            mux_in(e, ctl, p.ref, m, s, b, p.and_wire, xs, xt, ric)
            held = rd.r
            cin = p.and_wire
        else:
            cin = rd.cin
        comp(e, ctl, W)
        flip = [d for d in rd.dbits if d in p.inv] + ([cin] if cin in p.inv else [])
        xall(e, flip)
        c = cin
        rd.bits = []
        for i, a in enumerate(rd.dbits):
            out = rd.pair[i % 2]
            f_maj(e, c, a, W[i], out)
            if i:
                b = bits.take(); e.hmr(c, b); rd.bits.append(b)
            c = out
        f_top(e, c, W[n], W[n + 1])
        b = bits.take(); e.hmr(c, b); rd.bits.append(b)
        xall(e, flip[len(flip) - (cin in p.inv):] + list(reversed(flip[:len(flip) - (cin in p.inv)])))
        uncomp(e, ctl, W)
        e.lines += p.glue.get(rd.r, [])
    if held is not None:
        m, s, b, xs, xt, ric = p.mux[held]
        mux_out(e, rows[held - 1].ctl, p.ref, m, s, b, p.and_wire, abits.take(), xs, xt, ric)
    for w, b in p.drop:
        e.hmr(w, b)
    rest = [w for w in p.chain if w not in [d[0] for d in p.drop]]
    # 鏈上剩下的線（加上 D 最低兩位）翻回原本的極性，中間把 DIV2 第 1 列的 ctl 複本清掉
    xall(e, rest + [p.div[2]])
    e.cx(26, rest[0]); e.hmr(26, p.post_bit)
    xall(e, rest + [p.div[2], p.div[3]])
    return e.lines, rows


REV_LOW_RANGE = (32790, 33238)     # 反算的第 2、1 列（進位線夠用，整條進位鏈留著）
REV_CARRY = (25, 31, 27, 26, 22, 24, 23, 34, 35)


def emit_reverse_low(p: Params | None = None, rows_rev=(2, 1), bit0=2032):
    """反算第 2、1 列：COMP → 翻轉 → 進位全部重算（第 j 個進位補正向 HMR 的相位）→ TOP → 進位用 HMR+CZ 清掉 → 翻回 → UNCOMP。"""
    from div2 import r_step, r_top, r_unstep
    p = p or Params()
    _, rows = emit_forward(p)
    e = Emit()
    bits = Pool([], [bit0])
    for r in rows_rev:
        rd = rows[r - 1]
        W, ctl, n, cin = rd.W, rd.ctl, len(rd.dbits), rd.cin
        assert isinstance(cin, int) and n <= len(REV_CARRY), '只做進位輸入是一條線的列'
        comp(e, ctl, W)
        flip = [d for d in rd.dbits if d in p.inv] + ([cin] if cin in p.inv else [])
        xall(e, flip + W)
        steps, c = [], cin
        for i, a in enumerate(rd.dbits):
            out = REV_CARRY[i]
            r_step(e, c, a, W[i], out, rd.bits[i - 1] if i else None)
            steps.append((c, a, W[i], out))
            c = out
        r_top(e, c, W[n], W[n + 1], rd.bits[n - 1])
        for s in reversed(steps):
            r_unstep(e, *s, bits.take())
        xall(e, W + flip[len(flip) - (cin in p.inv):] + list(reversed(flip[:len(flip) - (cin in p.inv)])))
        uncomp(e, ctl, W)
    return e.lines


REV_MID_RANGE = (30559, 31930)     # 反算第 10..6 列（mux 進位、只有 4 條進位線）
REV_MAP = {27: 26, 23: 22, 29: 24}  # 正向量掉的鏈低位，反算時換到這幾條線


def segments(n, nw):
    """n 個進位、nw 條進位線：留下哪些進位（1 起算）。

    分 nw-1 段，每段算完只留最後一個進位；第 j 段最多 nw-j+1 個（其他留著的進位佔線），
    最後一個進位 c_n 單獨一段、用完就清。段長從後面往前填滿上限，每段至少 1。
    """
    m = nw - 1
    rest = n - 1
    lens = [0] * m
    for j in range(m - 1, 0, -1):
        lens[j] = min(nw - j, rest - j)
        rest -= lens[j]
    lens[0] = rest
    assert 1 <= lens[0] <= nw, (n, nw, lens)
    kept, k = [], 0
    for L in lens:
        k += L
        kept.append(k)
    return kept


def emit_reverse_mid(p: Params | None = None, rows_rev=(10, 9, 8, 7, 6), stack=(34, 27, 35, 30),
                     t=23, bit0=1947, mbit0=1601):
    """反算中間列：進位線不夠放整條鏈，用「分段只留段尾進位 + 量測後條件式重算」的做法。

    每列：mux 進位輸入算進 t → COMP → 翻轉 → 前向掃（段內進位算完就清，只留段尾）→ TOP →
    由高到低清留著的進位（HMR 量測；量到 1 才把前一段重算回來補相位，再清掉）→ 翻回 → UNCOMP → 清 mux。
    進位線用堆疊（後放先用），堆疊跨列延續。
    """
    from div2 import r_step, r_top, r_unstep
    p = p or Params()
    _, rows = emit_forward(p)
    e = Emit()
    bits = Pool([], [bit0])
    mbits = Pool([], [mbit0])
    free = list(stack)          # 尾端 = 下一個拿到的線

    def take():
        return free.pop()

    def give(w):
        free.append(w)

    def sumonly(c, a, b, z):
        e.cx(a, b); e.cx(c, b)
        if z is not None:
            e.z_if(c, z)

    def carry(c, a, b, out, m=None):
        """b 已是和的形式：out ^= 進位（m 給了就只在量到 1 時做）。"""
        e.cx(a, b); e.cx(c, a)
        e.lines.append(f'CCX q{a} q{b} q{out}' + (f' if b{m}' if m is not None else ''))
        e.cx(c, a); e.cx(a, b)
        e.lines.append(f'CX q{c} q{out}' + (f' if b{m}' if m is not None else ''))

    def cond_unstep(c, a, b, out, m, bit):
        e.lines.append(f'CX q{c} q{out} if b{m}')
        e.cx(a, b); e.cx(c, a); e.hmr(out, bit)
        e.push(m); e.cz_if(a, b, bit); e.pop()
        e.cx(c, a); e.cx(a, b)

    for r in rows_rev:
        rd = rows[r - 1]
        ctl, n = rd.ctl, len(rd.dbits)
        W = [REV_MAP.get(w, w) for w in rd.W]
        A, B, fb = rd.dbits, W, rd.bits
        mm, s, b_, xs, xt, ric = p.mux[r]
        mux_in(e, ctl, p.ref, mm, s, b_, t, xs, xt, ric)
        comp(e, ctl, W)
        flip = [d for d in rd.dbits if d in p.inv]
        xall(e, flip + W)
        kept = segments(n, len(stack))
        wire = {0: t}            # 進位編號 -> 線
        alive = [0]              # 還在的進位（遞增）

        def run(j):              # 用 c_j 清掉 c_{j+1}
            r_unstep(e, wire[j], A[j], B[j], wire[j + 1], bits.take())
            give(wire.pop(j + 1)); alive.remove(j + 1)

        # 前向掃
        for i in range(n):
            if i in kept and any(j not in kept and j != 0 for j in alive if j < i):
                # 段尾：先算這一位的和，清掉段內的進位，再把下一個進位算進騰出的線
                sumonly(wire[i], A[i], B[i], fb[i - 1])
                prev = max([k for k in kept if k < i] + [0])
                for j in reversed(range(prev, i - 1)):
                    run(j)
                w = take(); wire[i + 1] = w; alive.append(i + 1)
                carry(wire[i], A[i], B[i], w)
            else:
                w = take(); wire[i + 1] = w; alive.append(i + 1)
                r_step(e, wire[i], A[i], B[i], w, fb[i - 1] if i else None)
        r_top(e, wire[n], W[n], W[n + 1], fb[n - 1])
        for j in reversed(range(kept[-1], n)):
            run(j)
        # 由高到低清留著的進位
        for idx in reversed(range(len(kept))):
            k = kept[idx]
            pk = kept[idx - 1] if idx else 0
            if k == pk + 1:
                run(pk)
                continue
            m = mbits.take()
            wk = wire.pop(k); alive.remove(k)
            e.hmr(wk, m)
            give(wk)
            rec = []
            for j in range(pk, k - 1):
                w = take(); wire[j + 1] = w
                carry(wire[j], A[j], B[j], w, m)
                rec.append(j)
            c = wire[k - 1]
            e.z_if(c, m)
            e.cx(A[k - 1], B[k - 1]); e.cx(c, A[k - 1]); e.cz_if(A[k - 1], B[k - 1], m)
            e.cx(c, A[k - 1]); e.cx(A[k - 1], B[k - 1])
            for j in reversed(rec):
                cond_unstep(wire[j], A[j], B[j], wire[j + 1], m, bits.take())
                give(wire.pop(j + 1))
        xall(e, W + list(reversed(flip)))
        uncomp(e, ctl, W)
        mux_out(e, ctl, p.ref, mm, s, b_, t, bits.take(), xs, xt, ric)
    return e.lines


REV_HI_RANGE = (30220, 30559)     # 反算第 13..11 列（c1 在邊界段就算好留著）
REV_HI_HELD = {13: 27, 12: 35, 11: 30}   # 各列的 c1 留在哪條線（邊界段算的）


def emit_reverse_hi(p: Params | None = None, rows_rev=(13, 12, 11), held=None, order=(30, 35, 27, 34),
                    t=23, bit0=1932):
    """反算第 13..11 列：c1 已在線上（邊界段算好），其他進位整條鏈留著再清，最後用 mux 重算 c0 把 c1 清掉。

    每列：COMP → Z c1（補 c1 的正向相位）→ 翻轉 W[1:] → c2 放 t、其餘進位用 order 裡「還沒被占的線」的最後幾條
    → TOP → 由高到低清到 c2 → 翻回 → mux 算 c0 進 t、用 c0 清 c1 → UNCOMP → 清 mux。
    """
    from div2 import r_step, r_top, r_unstep
    p = p or Params()
    held = dict(REV_HI_HELD if held is None else held)
    _, rows = emit_forward(p)
    e = Emit()
    bits = Pool([], [bit0])
    for r in rows_rev:
        rd = rows[r - 1]
        ctl, n, A = rd.ctl, len(rd.dbits), rd.dbits
        W = [REV_MAP.get(w, w) for w in rd.W]
        assert not [d for d in A if d in p.inv], '這幾列的除數位不該是反相的'
        c1 = held.pop(r)
        busy = set(held.values()) | {c1}
        free = [w for w in order if w not in busy]
        outs = [t] + free[len(free) - (n - 2):] if n >= 2 else []
        comp(e, ctl, W)
        e.z_if(c1, rd.bits[0])
        xall(e, W[1:])
        wire = {1: c1}
        for i in range(1, n):
            wire[i + 1] = outs[i - 1]
            r_step(e, wire[i], A[i], W[i], wire[i + 1], rd.bits[i - 1] if i >= 2 else None)
        r_top(e, wire[n], W[n], W[n + 1], rd.bits[n - 1] if n >= 2 else None)
        for i in reversed(range(1, n)):
            r_unstep(e, wire[i], A[i], W[i], wire[i + 1], bits.take())
        xall(e, W[1:])
        mm, s, b_, xs, xt, ric = p.mux[r]
        mux_in(e, ctl, p.ref, mm, s, b_, t, xs, xt, ric)
        a, b, c = A[0], W[0], t
        bit = bits.take()
        e.cx(a, b); e.cx(c, b); e.cx(c, b); e.cx(c, a); e.cx(c, c1); e.hmr(c1, bit); e.cz_if(b, a, bit)
        e.cx(c, a); e.cx(c, b)
        uncomp(e, ctl, W)
        mux_out(e, ctl, p.ref, mm, s, b_, t, bits.take(), xs, xt, ric)
    return e.lines


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from simlib import load
    _, ops = load()
    mid = emit_reverse_mid()
    a, b = REV_MID_RANGE
    print(f'反算第 10..6 列 {len(mid)} 條（原 {b - a}），CCX {count(mid)}（原 {count(ops[a:b])}），逐字相同 = {mid == ops[a:b]}')
    if mid != ops[a:b]:
        for i, (x, y) in enumerate(zip(mid, ops[a:b])):
            if x != y:
                print('第一個不同：', a + i, repr(x), repr(y), ops[a + i - 4:a + i + 4])
                break
    hi = emit_reverse_hi()
    a, b = REV_HI_RANGE
    print(f'反算第 13..11 列 {len(hi)} 條（原 {b - a}），CCX {count(hi)}（原 {count(ops[a:b])}），逐字相同 = {hi == ops[a:b]}')
    if hi != ops[a:b]:
        for i, (x, y) in enumerate(zip(hi, ops[a:b])):
            if x != y:
                print('第一個不同：', a + i, repr(x), repr(y), ops[a + i - 4:a + i + 4])
                break
    low = emit_reverse_low()
    a, b = REV_LOW_RANGE
    print(f'反算第 2、1 列 {len(low)} 條（原 {b - a}），CCX {count(low)}（原 {count(ops[a:b])}），逐字相同 = {low == ops[a:b]}')
    if low != ops[a:b]:
        for i, (x, y) in enumerate(zip(low, ops[a:b])):
            if x != y:
                print('第一個不同：', a + i, repr(x), repr(y), ops[a + i - 3:a + i + 4])
                break
    fwd, rows = emit_forward()
    a, b = FWD_RANGE
    orig = ops[a:b]
    same = fwd == orig
    print(f'正向 {len(fwd)} 條（原 {len(orig)}），CCX {count(fwd)}（原 {count(orig)}），逐字相同 = {same}')
    if not same:
        for i, (x, y) in enumerate(zip(fwd, orig)):
            if x != y:
                print('第一個不同：', a + i, repr(x), repr(y))
                print('前後：', orig[max(0, i - 3):i + 5])
                break


if __name__ == '__main__':
    main()
