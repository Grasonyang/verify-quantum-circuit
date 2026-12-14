"""invsqrt 36 qubit 電路的 DIV2 階段產生器（正向 + 反算）。

DIV2 是一個非回復式除法：每一輪把除數 D 加到（或減掉）餘數視窗，視窗每輪往低位移一格，
視窗最高位就是下一輪的控制位元 ctl（＝商的位元，XOR 編碼）。
這裡的做法全部照 e7528f5d／19ac00a3 實際電路的構造重寫成有參數的迴圈：

  正向一輪：comp(ctl) → 兩條進位線來回用的漣波加法（進位算完立刻 HMR，相位修正延後）→ uncomp(ctl)
  反算一輪：comp(ctl) → 全部反相 → 同一個加法但進位全留著（重算出同一個進位時補 `Z if 正向位元`）
            → 進位用 HMR + CZ 清掉 → 全部反相 → uncomp(ctl)
  尾段（低位已經沒有線可放）：D 的低位直接丟掉，只留一個 AND 當近似進位；
            正向最後把延伸線 E 量測丟掉，反算開頭把它從 D 與各輪的 AND 重算回來。
  第 1 輪的反算：視窗最高位先 HMR，改用 Z／CZ 補相位，省 1 個 Toffoli。

輪的種類由「D0 對到鏈上的哪個位置 p0」決定（鏈 C 由低位到高位）：
  p0 >= 1  full    進位輸入是鏈上的線 C[p0-1]
  p0 == 0  ctlcin  進位輸入是 ctl
  p0 == -1 ext     D0 的和放進新的延伸線 E，進位輸入是 D0
  p0 <= -2 tail    丟掉 k = -1-p0 個 D 的低位，進位輸入是 AND：ctl ? D[k-1] : D[k-2]（D[-1] 當 1）

可調的參數（Params）：
  n_rounds   做幾輪（原電路 18）
  div        每一列加哪些除數線（原電路 D0..D6；拿掉低位就是比較窄的列）
  tail_cin   尾段某一輪的進位輸入不用 AND、改用現成的線（省 1 個 Toffoli，進位變近似）
  rev_wires  反算一般輪最多幾條進位線（原電路 7；6 = 每輪多 1 個 Toffoli）
  rev_spooky rev_wires = 6 時改用「量到 1 才重算」的做法，每輪期望只多 0.5 個 Toffoli
預設參數吐出來的正向和原電路逐字相同；反算只差第 17 輪原電路多消掉的幾個 CX（語意相同）。

用法：
  uv run python tools/invsqrt_gen/div2.py            # 印預設參數的輪表與指令數
"""
from __future__ import annotations

from dataclasses import dataclass, field

# e7528f5d 的接線
CHAIN = [29, 25, 31] + list(range(0, 15))   # 餘數／商的鏈，低位到高位（18 條）
DIV = list(range(15, 22))                   # 除數 D0..D6（最高位的 1 不佔線）

# 原電路階段的指令範圍（[起, 迄)）
FWD_RANGE = (3940, 5619)
REV_RANGE = (26834, 29549)


@dataclass
class Params:
    chain: list = field(default_factory=lambda: list(CHAIN))
    div: list = field(default_factory=lambda: list(DIV))
    n_rounds: int = 18
    ctl1: int = 26            # 第 1 輪 ctl 的複本
    ext: int = 27             # 正向的延伸線 E
    and_wire: int = 22        # 正向尾段放 AND 的線
    rev_ext: int = 22         # 反算重算 E 用的線
    rev_carry: tuple = (22, 24, 23, 30, 35, 27, 34)   # 反算的進位線（依序）
    rev_cin: tuple = (23, 24, 30, 35, 27, 34)         # 反算尾段放各輪 AND 的線
    # 正向每輪兩條進位線（第一條, 第二條）；沒列到的輪用 fwd_carry_rule
    fwd_carry: dict = field(default_factory=lambda: {
        **{r: (27, 23) for r in range(1, 10)}, 10: (23, 22), 11: (23, 22),
        12: (23, 34), 13: (34, 23), 14: (34, 23), 15: (23, 34), 16: (23, 34), 17: (34, 23)})
    # classical bit 編號池（照原電路；用完就拿 fresh_bit 之後的新編號）
    fwd_bits: tuple = tuple(range(145, 243))
    and_bits: tuple = tuple(range(1684, 1691))
    rev_bits: tuple = tuple(range(1801, 1906))
    top_bit: int = 1599
    fresh_bit: int = 2200
    # 尾段進位輸入的做法（輪 -> 做法）；沒列到的輪用 'and'（原電路，1 個 Toffoli）。
    # 'hi'：直接用 D[k-1]；'lo'：直接用 D[k-2]；'ctl'：直接用 ctl。這三種不花 Toffoli，但進位是近似的。
    tail_cin: dict = field(default_factory=dict)
    # 反算一般輪（full／ctlcin）最多同時用幾條進位線。原電路 7 條（每輪 7 個進位全留著）。
    # 設 6：先把第 5 個進位清掉騰出線，最後再重算一次，每輪多 1 個 Toffoli。
    rev_wires: int = 7
    # rev_wires = 6 時怎麼清「前一個進位已經不在」的那個進位：
    #   False：先把前一個進位重算回來再清（每輪固定 +1 個 Toffoli）
    #   True ：直接 HMR；量到 1 才重算前一個進位，用 Z + CZ 補相位（每輪期望 +0.5 個 Toffoli）
    rev_spooky: bool = False


class Emit:
    """收集 kmx 指令行。"""

    def __init__(self):
        self.lines = []

    def x(self, q): self.lines.append(f'X q{q}')
    def cx(self, a, b): self.lines.append(f'CX q{a} q{b}')
    def ccx(self, a, b, c): self.lines.append(f'CCX q{a} q{b} q{c}')
    def swap(self, a, b): self.lines.append(f'SWAP q{a} q{b}')
    def hmr(self, q, b): self.lines.append(f'HMR q{q} b{b}')
    def z_if(self, q, b): self.lines.append(f'Z q{q} if b{b}')
    def cz_if(self, a, b, bit): self.lines.append(f'CZ q{a} q{b} if b{bit}')
    def z(self, q): self.lines.append(f'Z q{q}')
    def cz(self, a, b): self.lines.append(f'CZ q{a} q{b}')
    def push(self, bit): self.lines.append(f'PUSH_CONDITION if b{bit}')
    def pop(self): self.lines.append('POP_CONDITION')


class Pool:
    """依序發 bit 編號；池子用完就發新的。"""

    def __init__(self, ids, fresh):
        self.ids = list(ids)
        self.fresh = fresh
        self.i = 0

    def take(self):
        if self.i < len(self.ids):
            self.i += 1
            return self.ids[self.i - 1]
        self.fresh[0] += 1
        return self.fresh[0] - 1


# ---------------------------------------------------------------- 輪表


@dataclass
class Round:
    r: int
    kind: str         # full / ctlcin / ext / tail
    ctl: int
    W: list           # 視窗（低位到高位）；full 含進位輸入線，tail 含 E
    dbits: list       # 這一輪真的加進去的 D 線
    k: int = 0        # tail：丟掉幾個 D 低位
    carry_bits: list = None   # 正向每個進位的 HMR 位元（反算補相位用）


def plan(p: Params):
    """算出每一輪的種類、視窗、用到的 D。"""
    C, D = p.chain, p.div
    nd = len(D)
    rounds = []
    for r in range(1, p.n_rounds + 1):
        top = len(C) - r
        p0 = top - (nd + 1)
        ctl = p.ctl1 if r == 1 else C[top + 1]
        if top < 0:
            raise ValueError(f'第 {r} 輪已經沒有鏈可用')
        if p0 >= 1:
            rounds.append(Round(r, 'full', ctl, C[p0 - 1:top + 1], list(D)))
        elif p0 == 0:
            rounds.append(Round(r, 'ctlcin', ctl, C[0:top + 1], list(D)))
        elif p0 == -1:
            rounds.append(Round(r, 'ext', ctl, C[0:top + 1], list(D[1:])))
        else:
            k = -1 - p0
            rounds.append(Round(r, 'tail', ctl, [p.ext] + C[0:top + 1], list(D[k:]), k))
    return rounds


# ---------------------------------------------------------------- 共用小段


def comp(e, ctl, W):
    for w in W:
        e.x(w); e.cx(ctl, w)


def uncomp(e, ctl, W):
    for w in W:
        e.cx(ctl, w); e.x(w)


def xall(e, W):
    for w in W:
        e.x(w)


def cin_source(p, rd):
    """尾輪的進位輸入：回傳 None（用 AND）或直接拿來用的線。"""
    how = p.tail_cin.get(rd.r, 'and')
    if how == 'and':
        return None
    if how == 'hi':
        return p.div[rd.k - 1]
    if how == 'lo':
        assert rd.k >= 2, 'k = 1 沒有 D[k-2]'
        return p.div[rd.k - 2]
    if how == 'ctl':
        return rd.ctl
    raise ValueError(how)


def and_in(e, ctl, D, k, t):
    """t = ctl ? D[k-1] : D[k-2]（k = 1 時 D[-1] 當 1）。1 個 Toffoli。"""
    if k == 1:
        e.x(D[0]); e.ccx(ctl, D[0], t); e.x(D[0]); e.x(t)
    else:
        lo, hi = D[k - 2], D[k - 1]
        e.cx(hi, lo); e.ccx(ctl, lo, t); e.cx(hi, lo); e.cx(lo, t)


def and_out(e, ctl, D, k, t, bit):
    """and_in 的反算：HMR + CZ，不花 Toffoli。"""
    if k == 1:
        e.x(t); e.x(D[0]); e.hmr(t, bit); e.cz_if(ctl, D[0], bit); e.x(D[0])
    else:
        lo, hi = D[k - 2], D[k - 1]
        e.cx(lo, t); e.cx(hi, lo); e.hmr(t, bit); e.cz_if(ctl, lo, bit); e.cx(hi, lo)


# ---------------------------------------------------------------- 正向


def f_maj(e, c, a, b, out):
    """out = MAJ(a, b, c)，b ^= a ^ c。"""
    e.cx(c, a); e.cx(c, b); e.ccx(a, b, out); e.cx(c, b); e.cx(c, a); e.cx(c, out)
    e.cx(a, b); e.cx(c, b)


def f_top(e, c, a, t):
    """視窗最高兩位：除數這一位固定是 1。t ^= (a | c)，a ^= c ^ 1。"""
    e.cx(c, a); e.x(c); e.ccx(c, a, t); e.x(c); e.cx(c, a); e.cx(c, t); e.x(a); e.cx(c, a)


def emit_forward(p: Params):
    """回傳 (指令行, 輪表)。輪表的 carry_bits 給反算用；另外回傳 E 的 HMR 位元。"""
    e = Emit()
    fresh = [p.fresh_bit]
    bits = Pool(p.fwd_bits, fresh)
    abits = Pool(p.and_bits, fresh)
    rounds = plan(p)
    D = p.div
    has_ext = False
    for rd in rounds:
        r, W, ctl = rd.r, rd.W, rd.ctl
        if r in p.fwd_carry:
            pair = p.fwd_carry[r]
        else:
            pair = (23, 34) if rd.kind == 'tail' else (23, 22) if has_ext or rd.kind != 'full' else (27, 23)
        if r == 1:
            e.cx(W[-1], ctl)
        rd.carry_bits = []
        if rd.kind == 'ext':
            e.cx(D[0], p.ext); e.cx(ctl, p.ext)
            has_ext = True
        src = cin_source(p, rd) if rd.kind == 'tail' else None
        if rd.kind == 'tail' and src is None:
            and_in(e, ctl, D, rd.k, p.and_wire)
        comp(e, ctl, W)
        # 進位輸入與要加的位置
        if rd.kind == 'full':
            cin, tgt = W[0], W[1:]
        elif rd.kind == 'ctlcin':
            cin, tgt = ctl, W
        elif rd.kind == 'ext':
            cin, tgt = D[0], W
        else:
            cin, tgt = (p.and_wire if src is None else src), W
        c = cin
        for i, a in enumerate(rd.dbits):
            out = pair[i % 2]
            f_maj(e, c, a, tgt[i], out)
            if i == 0:
                if rd.kind == 'full':
                    e.x(c)
            else:
                b = bits.take(); e.hmr(c, b); rd.carry_bits.append(b)
            c = out
        n = len(rd.dbits)
        f_top(e, c, tgt[n], tgt[n + 1])
        assert n + 2 == len(tgt), (r, n, len(tgt))
        if n:
            b = bits.take(); e.hmr(c, b); rd.carry_bits.append(b)
        uncomp(e, ctl, W)
        if rd.kind == 'tail' and src is None:
            and_out(e, ctl, D, rd.k, p.and_wire, abits.take())
    xall(e, reversed(p.chain))
    ext_bit = None
    if has_ext:
        ext_bit = bits.take(); e.hmr(p.ext, ext_bit)
    return e.lines, rounds, ext_bit


# ---------------------------------------------------------------- 反算


def r_step(e, c, a, b, out, z=None):
    """out = MAJ(a, b, c)，b ^= a ^ c；z 是進位 c 在正向的 HMR 位元。"""
    e.cx(a, b); e.cx(c, b)
    if z is not None:
        e.z_if(c, z)
    e.cx(a, b); e.cx(c, a); e.ccx(a, b, out); e.cx(c, a); e.cx(a, b); e.cx(c, out)


def r_unstep(e, c, a, b, out, bit):
    e.cx(c, out); e.cx(a, b); e.cx(c, a); e.hmr(out, bit); e.cz_if(a, b, bit); e.cx(c, a); e.cx(a, b)


def r_chain(e, p, bits, cin, dbits, tgt, top_a, top_t, fb, RC, step0=None):
    """反算一輪的加法本體：算進位鏈 → top → 把進位全部清掉。

    step0 = (做, 清) 給 full 輪的第一步用（進位輸入是鏈上的線）；None 表示第一步用一般的 r_step。
    fb[j] 是第 j+1 個進位在正向的 HMR 位元。線不夠（p.rev_wires < 進位數）時少留一個進位、之後重算。
    """
    n = len(dbits)
    short = n - p.rev_wires
    assert short in (0, 1) or n < p.rev_wires, '只做了少 1 條線的排法'
    wires = list(RC[:n]) if short <= 0 else list(RC[:n - 1])
    steps = []          # (c, a, b, out)
    c = cin
    for i in range(n):
        if short == 1 and i == n - 1:
            # 線不夠：把倒數第三個進位先清掉（它的前一個還在，可以乾淨地清），騰出線放最後一個進位
            victim = steps[n - 3]
            r_unstep(e, *victim, bits.take())
            out = victim[3]
        else:
            out = wires[i]
        if i == 0 and step0 is not None:
            step0[0](e, c, dbits[0], tgt[0], out)
        else:
            r_step(e, c, dbits[i], tgt[i], out, fb[i - 1] if i >= 1 else None)
        steps.append((c, dbits[i], tgt[i], out))
        c = out
    r_top(e, c, top_a, top_t, fb[n - 1])
    for i in reversed(range(n)):
        cc, a, b, out = steps[i]
        if short == 1 and p.rev_spooky and i == n - 3:
            continue        # 這個進位已經在上一步的條件區塊裡處理掉
        if short == 1 and i == n - 2:
            vc, va, vb, vout = steps[n - 3]
            if p.rev_spooky:
                # 前一個進位（在 vout 上）已經不在：直接量測。量到 1 才把前一個進位重算回來補相位。
                # 這個進位 = (a ⊕ 前)(b原 ⊕ 前) ⊕ 前；b 目前是「和」的形式，b ⊕ a = b原 ⊕ 前。
                m = bits.take()
                e.hmr(out, m)
                e.push(m)
                e.cx(va, vb); e.cx(vc, vb)
                r_step(e, vc, va, vb, vout)
                e.z(vout); e.cx(a, b); e.cx(vout, a); e.cz(a, b); e.cx(vout, a); e.cx(a, b)
                r_unstep(e, vc, va, vb, vout, bits.take())
                e.pop()
                continue
            # 固定做法：先把剛才清掉的那個重算回來（b 目前是「和」的形式，先還原）
            e.cx(va, vb); e.cx(vc, vb)
            r_step(e, vc, va, vb, vout)
        if i == 0 and step0 is not None:
            step0[1](e, cc, a, b, out, bits.take())
        else:
            r_unstep(e, cc, a, b, out, bits.take())


def r_top(e, c, a, t, z=None):
    e.x(a); e.cx(c, a)
    if z is not None:
        e.z_if(c, z)
    e.x(a); e.x(c); e.ccx(c, a, t); e.x(c); e.x(a); e.cx(c, t)


def r_step0_full(e, c, a, b, out):
    """full 輪的第一步：進位輸入是鏈上的線（反相過）。"""
    e.x(c); e.cx(a, b); e.cx(c, b); e.x(b); e.cx(a, b); e.cx(c, a); e.x(a); e.ccx(a, b, out)
    e.x(a); e.cx(c, a); e.cx(a, b); e.cx(c, out); e.x(out)


def r_unstep0_full(e, c, a, b, out, bit):
    e.cx(c, out); e.x(out); e.cx(a, b); e.cx(c, a); e.x(a); e.hmr(out, bit); e.cz_if(a, b, bit)
    e.x(a); e.cx(c, a); e.cx(a, b)


def emit_reverse(p: Params, rounds, ext_bit):
    e = Emit()
    fresh = [p.fresh_bit + 1000]
    bits = Pool(p.rev_bits, fresh)
    D = p.div
    RC = list(p.rev_carry)
    Er = p.rev_ext
    xall(e, reversed(p.chain))
    tails = [rd for rd in rounds if rd.kind == 'tail']
    exts = [rd for rd in rounds if rd.kind == 'ext']
    cin_wire = {}
    held = []      # 目前還留著 AND 的線
    if exts and not tails:
        # E = D0 ^ ctl，直接補相位，不用重算
        e.z_if(D[0], ext_bit); e.z_if(exts[0].ctl, ext_bit)
    if tails:
        # 把正向量測丟掉的 E 重算到 Er，順便把尾段各輪的 AND 都先算好留著
        e.cx(D[0], Er); e.cx(exts[0].ctl, Er)
        slot = 0
        for j, rd in enumerate(tails):
            if rd.dbits:
                e.cx(rd.dbits[0], Er)
            else:
                e.x(Er)
            src = cin_source(p, rd)
            if src is not None:
                e.cx(src, Er)         # 進位輸入本來就在線上，不用算
                cin_wire[rd.r] = src
                continue
            t = p.rev_cin[slot]
            and_in(e, rd.ctl, D, rd.k, t)
            e.cx(t, Er)
            if j == 0:
                # 第一個尾輪的 AND 之後從和位元取回，這裡先清掉
                and_out(e, rd.ctl, D, rd.k, t, bits.take())
            else:
                cin_wire[rd.r] = t
                held.append(t)
                slot += 1
        e.z_if(Er, ext_bit)
    for rd in reversed(rounds):
        r, W, ctl = rd.r, rd.W, rd.ctl
        if rd.kind == 'tail':
            W = [Er] + W[1:]      # 反算時 E 在 Er 這條線上
        fb = rd.carry_bits
        n = len(rd.dbits)
        src = cin_source(p, rd) if rd.kind == 'tail' else None
        if rd.kind == 'tail' and (rd is not tails[0] or src is not None):
            t = cin_wire[r]
            outs = [w for w in p.rev_cin if w not in held]
            comp(e, ctl, W); xall(e, W)
            c = t
            steps = []
            for i, a in enumerate(rd.dbits):
                r_step(e, c, a, W[i], outs[i], fb[i - 1] if i >= 1 else None)
                steps.append((c, a, W[i], outs[i]))
                c = outs[i]
            r_top(e, c, W[n], W[n + 1], fb[n - 1] if n else None)
            for s in reversed(steps):
                r_unstep(e, *s, bits.take())
            xall(e, W); uncomp(e, ctl, W)
            if src is None:
                and_out(e, ctl, D, rd.k, t, bits.take())
                held.remove(t)
            if rd is tails[0]:
                e.cx(D[0], Er); e.cx(exts[0].ctl, Er)    # Er 回到 0
        elif rd.kind == 'tail':
            # 第一個尾輪：Er 扣掉 D0^ctl_ext^D[k] 之後就是這輪的 AND（進位輸入）
            cx_e = exts[0].ctl
            a1 = rd.dbits[0]
            tw, c1 = p.rev_cin[1], p.rev_cin[0]
            outs = list(p.rev_cin[1:])
            e.cx(D[0], Er); e.cx(cx_e, Er); e.cx(a1, Er)
            W1 = W[1:]
            comp(e, ctl, W1)

            def tmp_on():
                e.cx(D[0], tw); e.cx(cx_e, tw); e.cx(ctl, tw); e.cx(Er, tw); e.x(tw)

            def tmp_off():
                e.x(tw); e.cx(Er, tw); e.cx(ctl, tw); e.cx(cx_e, tw); e.cx(D[0], tw)

            tmp_on()
            e.cx(Er, a1); e.ccx(tw, a1, c1); e.cx(Er, c1); e.cx(Er, a1)
            tmp_off()
            e.z_if(c1, fb[0])
            xall(e, W1)
            c = c1
            steps = []
            for i in range(1, n):
                r_step(e, c, rd.dbits[i], W[i], outs[i - 1], fb[i - 1] if i >= 2 else None)
                steps.append((c, rd.dbits[i], W[i], outs[i - 1]))
                c = outs[i - 1]
            r_top(e, c, W[n], W[n + 1], fb[n - 1] if n >= 2 else None)
            for s in reversed(steps):
                r_unstep(e, *s, bits.take())
            xall(e, W1)
            tmp_on()
            b = bits.take()
            e.cx(Er, a1); e.cx(Er, c1); e.hmr(c1, b); e.cz_if(tw, a1, b); e.cx(Er, a1)
            tmp_off()
            uncomp(e, ctl, W1)
            and_out(e, ctl, D, rd.k, Er, bits.take())
        elif rd.kind in ('ext', 'ctlcin'):
            cin = D[0] if rd.kind == 'ext' else ctl
            comp(e, ctl, W); xall(e, W)
            r_chain(e, p, bits, cin, rd.dbits, W[:n], W[n], W[n + 1], fb, RC)
            xall(e, W); uncomp(e, ctl, W)
        elif r >= 2:
            comp(e, ctl, W); xall(e, W)
            r_chain(e, p, bits, W[0], rd.dbits, W[1:n + 1], W[n + 1], W[n + 2], fb, RC,
                    step0=(r_step0_full, r_unstep0_full))
            xall(e, W); uncomp(e, ctl, W)
        else:
            # 第 1 輪：最高位先量測丟掉，用 Z／CZ 補相位（省掉 top 的 Toffoli）
            top = W[-1]
            Wl = W[:-1]
            e.cx(ctl, top); e.hmr(top, p.top_bit)
            comp(e, ctl, Wl); xall(e, Wl)
            c = W[0]
            steps = []
            for i, a in enumerate(rd.dbits):
                b_, out = W[i + 1], RC[i]
                e.cx(c, a); e.cx(c, b_); e.ccx(a, b_, out); e.cx(c, b_); e.cx(c, a); e.cx(c, out)
                steps.append((c, a, b_, out))
                c = out
            a_top = W[n + 1]
            e.z_if(a_top, p.top_bit); e.z_if(c, p.top_bit); e.cz_if(a_top, c, p.top_bit)
            e.x(a_top); e.cx(c, a_top)
            for i in reversed(range(n)):
                c_, a, b_, out = steps[i]
                e.z_if(out, fb[i])
                bit = bits.take()
                e.cx(c_, out); e.cx(c_, a); e.cx(c_, b_); e.hmr(out, bit); e.cz_if(a, b_, bit)
                e.cx(c_, b_); e.cx(c_, a); e.cx(a, b_); e.cx(c_, b_)
            e.x(W[0])
            xall(e, Wl); uncomp(e, ctl, Wl)
            e.swap(ctl, top)
    return e.lines


def emit(p: Params | None = None):
    """回傳 (正向指令行, 反算指令行, 輪表)。"""
    p = p or Params()
    fwd, rounds, ext_bit = emit_forward(p)
    rev = emit_reverse(p, rounds, ext_bit)
    return fwd, rev, rounds


def count(lines, name='CCX'):
    return sum(1 for s in lines if s.split()[0] == name)


if __name__ == '__main__':
    fwd, rev, rounds = emit()
    for rd in rounds:
        print(f'輪 {rd.r:2} {rd.kind:6} ctl q{rd.ctl:<2} 視窗 {len(rd.W):2} 條  加 D×{len(rd.dbits)}  丟 {rd.k}')
    print(f'正向 {len(fwd)} 條指令，CCX {count(fwd)}；反算 {len(rev)} 條指令，CCX {count(rev)}')
