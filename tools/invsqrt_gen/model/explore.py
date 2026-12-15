"""解讀用的小工具：載入取樣軌跡、在某個切點找一個整數值的每個位元落在哪條線。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trace as T  # noqa: E402

_d = None


def data(end=11700):
    global _d
    if _d is None:
        z = np.load(T.OUT / f'sample-0-{end}.npz')
        _d = (z['xs'].astype(np.int64), z['st'])
    return _d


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
    for _ in range(2):
        r = r - (r * r > v)
        r = r + ((r + 1) * (r + 1) <= v)
    return r


def show(p, value, nbits, lo=0, sel=None, name=''):
    xs, st = data()
    s = st[p] if sel is None else st[p][sel]
    v = value if sel is None else value[sel]
    res = T.locate(s, v, nbits, lo)
    txt = ' '.join(f"{i}:{'~' if inv else ''}q{q}" + ('' if f == 1 else f'({f:.3f})') for i, q, inv, f in res)
    print(f'@{p} {name}: {txt}')
    return res


def const_wires(p, sel=None):
    """切點 p 哪些線是常數（0 或 1）。"""
    xs, st = data()
    s = st[p] if sel is None else st[p][sel]
    out = {}
    for q in range(T.NQ):
        b = T.bit(s, q)
        if b.min() == b.max():
            out[q] = int(b[0])
    return out
