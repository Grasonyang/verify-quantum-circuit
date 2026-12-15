"""解讀用：用 gsim 取原電路任一指令之前的全部 x 狀態，讀暫存器、找位元在哪條線。

  S = States()           # 正向電路（量測結果全 0）
  b = S.bits(cut)        # (36, N) uint8，第 q 列 = 線 q
  v = S.reg(cut, [q...]) # 讀成 int64（低位到高位），q 前面加 '~' 的字串代表反相
  S.find(cut, value, nbits)  每個位元落在哪條線（含反相）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import gsim  # noqa: E402
from simlib import MAX_X, NQ, load  # noqa: E402

XS = np.arange(1, MAX_X + 1, dtype=np.int64)


def norm(x):
    """m = x·4^k ∈ [2^20, 2^22)，k = 補了幾對零。"""
    m = x.copy()
    k = np.zeros_like(x)
    for _ in range(11):
        sh = m < (1 << 20)
        m = np.where(sh, m << 2, m)
        k += sh
    return m, k


def isqrt(v):
    r = np.floor(np.sqrt(v.astype(np.float64))).astype(np.int64)
    for _ in range(3):
        r = r - (r * r > v)
        r = r + ((r + 1) * (r + 1) <= v)
    return r


class States:
    def __init__(self, ops=None):
        self.ops = ops if ops is not None else load()[1]
        self.cops = gsim.compile_ops(self.ops)
        self.cache = {}

    def packed(self, cut):
        if cut not in self.cache:
            prev = max([c for c in self.cache if c <= cut], default=0)
            st = self.cache[prev].copy() if prev else gsim.pack_x(XS.astype(np.uint64))
            gsim.run(st, self.cops[prev:cut])
            self.cache[cut] = st
        return self.cache[cut]

    def bits(self, cut):
        st = self.packed(cut)
        return np.array([gsim.unpack(st[q], MAX_X) for q in range(NQ)])

    def wire(self, cut, q):
        return gsim.unpack(self.packed(cut)[q], MAX_X).astype(np.int64)

    def reg(self, cut, qs):
        v = np.zeros(MAX_X, dtype=np.int64)
        for i, q in enumerate(qs):
            s = str(q)
            inv = s.startswith('~')
            b = self.wire(cut, int(s.lstrip('~q')))
            v |= ((1 - b) if inv else b) << i
        return v

    def find(self, cut, value, nbits, lo=0, sel=None):
        B = self.bits(cut)
        if sel is not None:
            B = B[:, sel]
            value = value[sel]
        out = []
        n = B.shape[1]
        for i in range(lo, lo + nbits):
            t = ((value >> i) & 1).astype(np.uint8)
            best = None
            for q in range(NQ):
                m = int((B[q] == t).sum())
                for inv, mm in ((False, m), (True, n - m)):
                    if best is None or mm > best[0]:
                        best = (mm, q, inv)
            out.append((i, ('~' if best[2] else '') + f'q{best[1]}', round(best[0] / n, 5)))
        return out

    def consts(self, cut):
        B = self.bits(cut)
        return {q: int(B[q][0]) for q in range(NQ) if B[q].min() == B[q].max()}
