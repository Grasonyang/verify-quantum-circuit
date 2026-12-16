"""每條指令之後有幾條線「不是全部 x 都 0」（活線數），用 gsim 位元切片跑全部 x。

量測結果用隨機數（條件區塊照實執行）。輸出每個指令位置的活線數與活線集合的變化。
用法：.venv/bin/python tools/invsqrt_gen/q35/live.py [電路.kmb] [輸出.npz]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools' / 'invsqrt_gen'))
sys.path.insert(0, str(ROOT / 'tools' / 'invsqrt_gen' / 'model'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsim  # noqa: E402
from simlib import BASE, MAX_X, load  # noqa: E402
from bsim import BSim  # noqa: E402


def profile(path=BASE, seed=5, xs=None):
    """回傳 (ops, live[i] = 指令 i 之後的活線位元遮罩（int）)。"""
    _, ops = load(path)
    cops = gsim.compile_ops(ops)
    xs = np.arange(1, MAX_X + 1, dtype=np.uint64) if xs is None else xs
    st = gsim.pack_x(xs)
    pad = st.shape[1] * 64 - len(xs)
    lastmask = np.uint64((1 << (64 - pad)) - 1) if pad else ~np.uint64(0)
    sim = BSim(st, np.random.default_rng(seed))
    nz = [bool(st[q].any()) for q in range(st.shape[0])]
    live = np.zeros(len(cops), dtype=np.int64)
    for i, op in enumerate(cops):
        for q in sim.step(op):
            row = st[q]
            nz[q] = bool(row[:-1].any()) or bool(row[-1] & lastmask)
        live[i] = sum(1 << q for q in range(len(nz)) if nz[q])
    return ops, live


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else BASE
    out = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / 'out/invsqrt_gen/q35/live-base.npz')
    ops, live = profile(path)
    cnt = np.array([bin(int(v)).count('1') for v in live])
    np.savez_compressed(out, live=live, cnt=cnt)
    print('最大活線數', cnt.max(), '；36 條全活的指令數', int((cnt == 36).sum()))
    # 36 條全活的區間
    idx = np.flatnonzero(cnt >= 36)
    if len(idx):
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        for r in runs:
            print(f'  [{r[0]}, {r[-1]}]  長 {len(r)}')


if __name__ == '__main__':
    main()
