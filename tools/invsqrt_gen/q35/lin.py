"""活線 = 36 的位置上，找「可以便宜清掉的線」：全部 x，位元切片上的 GF(2) 消去。

  線性：線 q = 其他線的 XOR（加常數）→ 用 CX 就能清掉，0 Toffoli。
  一次乘積：線 q = 其他線的 XOR + 某兩條線的 AND → 量測清掉 0 Toffoli，之後要用時 1 個 Toffoli 算回來。
用法：.venv/bin/python tools/invsqrt_gen/q35/lin.py [電路.kmb] 位置...
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'tools' / 'invsqrt_gen'))
sys.path.insert(0, str(ROOT / 'tools' / 'invsqrt_gen' / 'model'))
import gsim  # noqa: E402
from bsim import BSim  # noqa: E402
from simlib import BASE, MAX_X, load  # noqa: E402


def snapshots(path, cuts, seed=5):
    _, ops = load(path)
    cops = gsim.compile_ops(ops)
    xs = np.arange(1, MAX_X + 1, dtype=np.uint64)
    st = gsim.pack_x(xs)
    sim = BSim(st, np.random.default_rng(seed))
    want, out = set(cuts), {}
    for i, op in enumerate(cops[:max(cuts) + 1]):
        sim.step(op)
        if i in want:
            out[i] = st.copy()
    pad = st.shape[1] * 64 - MAX_X
    ones = np.full(st.shape[1], ~np.uint64(0), dtype=np.uint64)
    if pad:
        ones[-1] = np.uint64((1 << (64 - pad)) - 1)
    return ops, out, ones


class Basis:
    def __init__(self):
        self.rows, self.piv = [], []

    def reduce(self, v):
        v = v.copy()
        for r, (w, b) in zip(self.rows, self.piv):
            if (v[w] >> np.uint64(b)) & np.uint64(1):
                v ^= r
        return v

    def add(self, v):
        v = self.reduce(v)
        nz = np.flatnonzero(v)
        if not len(nz):
            return False
        w = int(nz[0])
        b = (int(v[w]) & -int(v[w])).bit_length() - 1
        self.rows.append(v)
        self.piv.append((w, b))
        return True


def analyse(st, ones, quad=True):
    live = [q for q in range(36) if st[q].any()]
    lin, qd = [], []
    prods = {}
    if quad:
        for i, a in enumerate(live):
            for b in live[i + 1:]:
                prods[(a, b)] = st[a] & st[b]
    for q in live:
        B = Basis()
        B.add(ones)
        for p in live:
            if p != q:
                B.add(st[p])
        r = B.reduce(st[q])
        if not r.any():
            lin.append(q)
            continue
        if quad:
            for (a, b), pv in prods.items():
                if a == q or b == q:
                    continue
                if np.array_equal(B.reduce(pv), r):
                    qd.append((q, a, b))
                    break
    return live, lin, qd


def _quad_ok(st, ones, live, q, a, b):
    B = Basis()
    B.add(ones)
    for p in live:
        if p != q:
            B.add(st[p])
    B.add(st[a] & st[b])
    return not B.reduce(st[q]).any()


def main():
    args = sys.argv[1:]
    path = BASE
    if args and not args[0].isdigit():
        path, args = args[0], args[1:]
    cuts = [int(a) for a in args]
    ops, snap, ones = snapshots(path, cuts)
    rng = np.random.default_rng(0)
    cols = np.sort(rng.choice(len(ones) - 1, 3000, replace=False))
    for c in cuts:
        # 先在 3000 個隨機字（約 19 萬個 x）上篩，候選再用全部 x 確認
        live, lin, qd = analyse(snap[c][:, cols], ones[cols])
        full = snap[c]
        _, lin_f, _ = analyse(full, ones, quad=False)
        lin = [q for q in lin if q in lin_f]
        qd = [t for t in qd if _quad_ok(full, ones, live, *t)]
        print(f'{c:6} 活 {len(live)}  線性可清 {lin}  一個 AND 可清 {qd}   ({ops[c]})', flush=True)


if __name__ == '__main__':
    main()
