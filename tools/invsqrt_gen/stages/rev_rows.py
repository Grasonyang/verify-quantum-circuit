"""主除法反算「規則列」的真正產生器（取代 main_rev_row.tpl 列樣板）。

一列（full 列，ctl = C[t+1]，視窗 W = C[t-n-2 .. t]，進位輸入 c0 = W[0]，加 n 位除數 D）：
  comp(ctl, W 由高到低) → 全反相 → 本體 → 全反相 → comp(ctl, W 由高到低)
本體 = 把正向那一列的加法重算一次再清掉，只用少數幾條進位線（原電路 3 條：q22 q34 q27）。
規則（n = 7、3 條線時和原電路逐字相同）：
  前向掃：第 i 位先算和（sumonly，補正向 HMR 的 Z），若 c_{i-1} 不在 kept 裡就用 c_{i-2} 清掉，
          再算 c_{i+1}（放進「優先序最前面的空線」）。沒有空線時把最低的 kept 進位 X 量測丟掉 → 分兩支。
  TOP 之後的收尾（drain），每一步：
    (a) 最高的進位若「前一個進位還在」且高於所有待補的量測，就用前一個清掉（不花 Toffoli）；
    (b) 否則有待補的量測（量到 1）：從下面最近的還在的進位重算到 c_{k-1}，補 Z c_{k-1} 與 CZ，
        再由高到低清掉；若上面還有進位沒處理，最低的那個重算結果留著（之後當別的重算的起點）；
    (c) 否則把最高的進位 X 量測丟掉 → 分兩支（量到 1 的那支多一筆待補）。
  分支：量到 0 的那支先吐、再吐量到 1 的；兩支各自繼續，所有會留下作用的閘都加上分支條件 bit，
        成對抵銷的 CX／X 不加條件（和原電路一樣）。條件 bit 用 BIT_INVERT 組出 cond∧¬m、cond∧m。
bit：分支以前的一般清進位用 B 池，其他（量測、條件 bit、分支裡的清進位）依序用 A 池。
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from div2 import comp, xall  # noqa: E402


class Seq:
    """依序發 bit 編號。"""

    def __init__(self, base):
        self.n = base

    def take(self):
        self.n += 1
        return self.n - 1


def _if(cond):
    return '' if cond is None else f' if b{cond}'


class RowRev:
    def __init__(self, lines, W, ctl, dbits, fb, wires, kept, A, B, kind='full', c0wire=None, zextra=None):
        self.L = lines
        self.c0w = ctl if c0wire is None else c0wire     # cin 列的進位輸入線（預設 ctl；mux 列是 mux 的目標線）
        self.zextra = dict(zextra or {})                 # 進位編號 -> bit：前向掃算這個進位時在 CCX 後補 Z（正向的 b291）
        self.W, self.ctl, self.D, self.fb = W, ctl, dbits, fb
        self.n = len(dbits)
        self.kind = kind            # full：進位輸入是視窗最低位（反相過）；cin：進位輸入是 ctl
        self.off = 1 if kind == 'full' else 0
        assert len(W) == self.n + 2 + self.off, (len(W), self.n, kind)
        self.wires, self.kept = list(wires), set(kept)
        self.A, self.B = A, B

    # ------------------------------------------------ 位置
    def a(self, i): return self.D[i]
    def b(self, i): return self.W[self.off + i]
    def c0(self): return self.W[0] if self.kind == 'full' else self.c0w
    def special(self, i): return i == 0 and self.kind == 'full'   # c0 是反相過的鏈線

    # ------------------------------------------------ 零件（cond = None 表示不加條件）
    def o(self, s, cond=None):
        self.L.append(s + _if(cond))

    def zand(self, q, z, cond):
        """Z q，條件 = cond ∧ z（正向 HMR bit）。"""
        if cond is None:
            self.o(f'Z q{q} if b{z}')
            return
        nb = self.A.take()
        self.o(f'PUSH_CONDITION if b{cond}'); self.o(f'PUSH_CONDITION if b{z}')
        self.o(f'BIT_INVERT b{nb}'); self.o('POP_CONDITION'); self.o('POP_CONDITION')
        self.o(f'Z q{q} if b{nb}')

    def step0(self, out):
        c, a, b = self.c0(), self.a(0), self.b(0)
        for s in (f'X q{c}', f'CX q{a} q{b}', f'CX q{c} q{b}', f'X q{b}', f'CX q{a} q{b}', f'CX q{c} q{a}',
                  f'X q{a}', f'CCX q{a} q{b} q{out}', f'X q{a}', f'CX q{c} q{a}', f'CX q{a} q{b}',
                  f'CX q{c} q{out}', f'X q{out}'):
            self.o(s)

    def sumonly(self, c, i, cond):
        a, b = self.a(i), self.b(i)
        self.o(f'CX q{a} q{b}', cond); self.o(f'CX q{c} q{b}', cond)
        if i >= 1:
            self.zand(c, self.fb[i - 1], cond)

    def carry(self, c, i, out, cond, zx=None):
        """位置 i 已是和的形式：out ^= c_{i+1}。zx：CCX 後補 `Z out if zx`。"""
        a, b = self.a(i), self.b(i)
        if self.special(i):
            self.o(f'CX q{a} q{b}'); self.o(f'CX q{c} q{a}'); self.o(f'X q{a}')
            self.o(f'CCX q{a} q{b} q{out}', cond)
            self.o(f'X q{a}'); self.o(f'CX q{c} q{a}'); self.o(f'CX q{a} q{b}')
            self.o(f'CX q{c} q{out}', cond); self.o(f'X q{out}', cond)
        else:
            self.o(f'CX q{a} q{b}'); self.o(f'CX q{c} q{a}')
            self.o(f'CCX q{a} q{b} q{out}', cond)
            if zx is not None:
                assert cond is None, '分支裡的額外 Z 還沒做'
                self.o(f'Z q{out} if b{zx}')
            self.o(f'CX q{c} q{a}'); self.o(f'CX q{a} q{b}')
            self.o(f'CX q{c} q{out}', cond)

    def unstep(self, c, i, out, cond):
        """用 c_i（在 c）清掉 c_{i+1}（在 out）。"""
        a, b = self.a(i), self.b(i)
        bit = (self.B if cond is None else self.A).take()
        self.o(f'CX q{c} q{out}', cond)
        if self.special(i):
            self.o(f'X q{out}', cond)
        self.o(f'CX q{a} q{b}'); self.o(f'CX q{c} q{a}')
        if self.special(i):
            self.o(f'X q{a}')
        if cond is None:
            self.o(f'HMR q{out} b{bit}'); self.o(f'CZ q{a} q{b} if b{bit}')
        else:
            self.o(f'PUSH_CONDITION if b{cond}'); self.o(f'HMR q{out} b{bit}')
            self.o(f'CZ q{a} q{b} if b{bit}'); self.o('POP_CONDITION')
        if self.special(i):
            self.o(f'X q{a}')
        self.o(f'CX q{c} q{a}'); self.o(f'CX q{a} q{b}')

    def top(self, c, cond):
        n = self.n
        a, t = self.W[n + self.off], self.W[n + self.off + 1]
        self.o(f'X q{a}', cond); self.o(f'CX q{c} q{a}', cond)
        if n:
            self.zand(c, self.fb[n - 1], cond)
        self.o(f'X q{a}'); self.o(f'X q{c}'); self.o(f'CCX q{c} q{a} q{t}', cond)
        self.o(f'X q{c}'); self.o(f'X q{a}'); self.o(f'CX q{c} q{t}', cond)

    def fixphase(self, c, i, cond):
        """量到 1 的 c_{i+1}：補 (-1)^{c_{i+1}} = Z c_i 與 CZ（c 是 c_i 的線）。"""
        assert cond is not None and not self.special(i), '只做了一般位置、在分支裡的補相位'
        a, b = self.a(i), self.b(i)
        self.o(f'Z q{c} if b{cond}')
        self.o(f'CX q{a} q{b}'); self.o(f'CX q{c} q{a}'); self.o(f'CZ q{a} q{b} if b{cond}')
        self.o(f'CX q{c} q{a}'); self.o(f'CX q{a} q{b}')

    def measure(self, q, cond):
        """X 量測 q；回傳 (量到 0 的條件 bit, 量到 1 的條件 bit)。"""
        m = self.A.take()
        self.o(f'HMR q{q} b{m}', cond)
        if cond is None:
            nm = self.A.take()
            self.o(f'BIT_INVERT b{nm}'); self.o(f'BIT_INVERT b{nm} if b{m}')
            return nm, m
        nm = self.A.take()
        self.o(f'PUSH_CONDITION if b{cond}'); self.o(f'BIT_INVERT b{nm}'); self.o(f'BIT_INVERT b{nm} if b{m}')
        self.o('POP_CONDITION')
        y = self.A.take()
        self.o(f'PUSH_CONDITION if b{cond}'); self.o(f'PUSH_CONDITION if b{m}'); self.o(f'BIT_INVERT b{y}')
        self.o('POP_CONDITION'); self.o('POP_CONDITION')
        return nm, y

    # ------------------------------------------------ 排程
    def wire_of(self, st, k):
        return self.c0() if k == 0 else st['alive'][k]

    def take(self, st, k):
        used = set(st['alive'].values())
        for w in self.wires:
            if w not in used:
                st['alive'][k] = w
                return w
        raise RuntimeError(f'沒有空的進位線（要放 c{k}）')

    def has_free(self, st):
        return len(st['alive']) < len(self.wires)

    def clear(self, st, k, cond):
        """用 c_{k-1} 清掉 c_k。"""
        self.unstep(self.wire_of(st, k - 1), k - 1, st['alive'][k], cond)
        del st['alive'][k]

    def run(self):
        st = {'alive': {}, 'pending': []}
        self.L_start = len(self.L)
        if self.kind == 'full':
            w = self.take(st, 1)
            self.step0(w)
            self.sweep(st, 1, None, False)
        else:
            self.sweep(st, 0, None, False)

    def sweep(self, st, i, cond, summed):
        n = self.n
        while i < n:
            c = self.wire_of(st, i)
            if not summed:
                self.sumonly(c, i, cond)
                if i in self.kept:
                    # 段尾：清掉上一個 kept 之後的段內進位（由高到低）
                    prev = max([k for k in self.kept if k < i], default=0)
                    for j in range(i - 1, prev, -1):
                        if j in st['alive']:
                            assert j - 1 == 0 or j - 1 in st['alive'], f'c{j} 清不掉'
                            self.clear(st, j, cond)
            if not self.has_free(st):
                k = min(j for j in st['alive'] if j in self.kept and j < i)
                q = st['alive'][k]
                c0b, c1b = self.measure(q, cond)
                for out, br in ((0, c0b), (1, c1b)):
                    s2 = copy.deepcopy(st)
                    del s2['alive'][k]
                    if out:
                        s2['pending'].append(k)
                    self.sweep(s2, i, br, True)
                return
            w = self.take(st, i + 1)
            self.carry(c, i, w, cond, self.zextra.get(i + 1))
            summed = False
            i += 1
        self.top(self.wire_of(st, n), cond)
        self.drain(st, cond)

    def drain(self, st, cond):
        while st['alive'] or st['pending']:
            al, pend = st['alive'], st['pending']
            if al:
                j = max(al)
                if (j - 1 == 0 or j - 1 in al) and j > max(pend, default=0):
                    self.clear(st, j, cond)
                    continue
            if pend:
                k = min(pend)
                pend.remove(k)
                base = max([j for j in al if j < k], default=0)
                rec = list(range(base + 1, k))
                for j in rec:
                    w = self.take(st, j)
                    self.carry(self.wire_of(st, j - 1), j - 1, w, cond)
                self.fixphase(self.wire_of(st, k - 1), k - 1, cond)
                hold = rec[:1] if rec and any(j > k for j in al) else []
                for j in reversed(rec):
                    if j not in hold:
                        self.clear(st, j, cond)
                continue
            j = max(al)
            q = al[j]
            c0b, c1b = self.measure(q, cond)
            for out, br in ((0, c0b), (1, c1b)):
                s2 = copy.deepcopy(st)
                del s2['alive'][j]
                if out:
                    s2['pending'].append(j)
                self.drain(s2, br)
            return


def emit_row(lines, ctl, W, dbits, fb, wires=(22, 34, 27), kept=None, A=None, B=None, kind='full',
             c0wire=None, zextra=None, mux=None):
    """一整列（含前後的 comp 與全反相）。kept 預設 = 小於 n 的偶數號進位。

    kind：full（main_fwd 的 full 列）、ctlcin（進位輸入 = ctl）、ctlinv（進位輸入 = ¬ctl，前後多翻 ctl）、
          tail（窄列：進位輸入是 c0wire，可能是一條 D 線，或 mux=(開, 關) 兩個函式在本體前後算出／清掉）。
    """
    n = len(dbits)
    kept = set(range(2, n, 2)) if kept is None else set(kept)
    e = _E(lines)
    comp(e, ctl, list(reversed(W)))
    xall(e, ([ctl] if kind == 'ctlinv' else []) + list(W))
    if mux:
        mux[0](e)
    RowRev(lines, W, ctl, dbits, fb, wires, kept, A, B, 'full' if kind == 'full' else 'cin', c0wire, zextra).run()
    if mux:
        mux[1](e, B.take())
    xall(e, list(W) + ([ctl] if kind == 'ctlinv' else []))
    comp(e, ctl, list(reversed(W)))


class _E:
    """讓 div2.comp／xall 寫進同一個 list。"""

    def __init__(self, lines):
        self.lines = lines

    def x(self, q): self.lines.append(f'X q{q}')
    def cx(self, a, b): self.lines.append(f'CX q{a} q{b}')
    def ccx(self, a, b, c): self.lines.append(f'CCX q{a} q{b} q{c}')
    def hmr(self, q, b): self.lines.append(f'HMR q{q} b{b}')
    def cz_if(self, a, b, bit): self.lines.append(f'CZ q{a} q{b} if b{bit}')
