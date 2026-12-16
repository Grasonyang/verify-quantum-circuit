"""位元切片模擬（gsim.run 的逐條版本，條件堆疊跨呼叫保留），給活線分析用。"""
from __future__ import annotations

import numpy as np

FULL = ~np.uint64(0)


class BSim:
    def __init__(self, st, rng):
        self.st, self.rng = st, rng
        self.bits, self.stack, self.mask = {}, [], None
        self.zero = np.zeros(st.shape[1], dtype=np.uint64)

    def step(self, op):
        """執行一條；回傳被改到的線。"""
        name, a, cond = op
        st, bits = self.st, self.bits
        if name == 'PUSH_CONDITION':
            self.stack.append(self.mask)
            m = bits.get(cond, self.zero)
            self.mask = m if self.mask is None else (self.mask & m)
            return ()
        if name == 'POP_CONDITION':
            self.mask = self.stack.pop()
            return ()
        m = self.mask
        if cond is not None:
            c = bits.get(cond, self.zero)
            m = c if m is None else (m & c)
        if name == 'CX':
            st[a[1]] ^= st[a[0]] if m is None else st[a[0]] & m
            return (a[1],)
        if name == 'X':
            st[a[0]] ^= FULL if m is None else m
            return (a[0],)
        if name == 'CCX':
            v = st[a[0]] & st[a[1]]
            st[a[2]] ^= v if m is None else v & m
            return (a[2],)
        if name in ('SWAP', 'CSWAP'):
            p, q = a[-2], a[-1]
            d = st[p] ^ st[q]
            if name == 'CSWAP':
                d &= st[a[0]]
            if m is not None:
                d &= m
            st[p] ^= d
            st[q] ^= d
            return (p, q)
        if name == 'HMR':
            r = self.rng.integers(0, 2**64, st.shape[1], dtype=np.uint64)
            if m is None:
                st[a[0]][:] = 0
                bits[a[1]] = r
            else:
                st[a[0]] &= ~m
                bits[a[1]] = (bits.get(a[1], self.zero) & ~m) | (r & m)
            return (a[0],)
        if name == 'BIT_INVERT':
            bits[a[0]] = bits.get(a[0], self.zero) ^ (FULL if m is None else m)
            return ()
        return ()
