"""產生器的回歸測試（不到 1 分鐘）。

  1. 預設參數的正向要和原電路逐字相同
  2. 預設參數的反算和原電路只能差在第 17 輪那幾個互相抵銷的 CX
  3. 接回電路後，對 x = 1..131072 模擬：x 還原、scratch 歸零、最後相位和原電路每個 x 都相同
  4. 靜態 Toffoli 數：正向 122、反算 121；rev_wires=6 時反算 130

用法：uv run python tools/invsqrt_gen/selftest.py
"""
from __future__ import annotations

import difflib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build  # noqa: E402
import div2  # noqa: E402
from simlib import WIDTH, circuit, load, read_all, start  # noqa: E402


def run(decl, ops, xs, seed=3):
    sim = start(xs, seed)
    sim.do(circuit(decl, ops))
    q = read_all(sim)
    xout = (q[:WIDTH].astype(np.uint64) << np.arange(WIDTH, dtype=np.uint64)[:, None]).sum(axis=0)
    phase = np.array([float(sim.read_shot_phase(i)) % 2 for i in range(len(xs))])
    return xout, q[WIDTH:].any(axis=0), phase


def main():
    decl, ops = load()
    fwd, rev, _ = div2.emit()
    (fa, fb), (ra, rb) = div2.FWD_RANGE, div2.REV_RANGE
    assert fwd == ops[fa:fb], '正向和原電路不同'
    diff = [s[2:] for s in difflib.ndiff(ops[ra:rb], rev) if s[:1] in '+-']
    assert all(s in ('CX q21 q22', 'X q29', 'CX q34 q29') for s in diff), diff
    assert (div2.count(fwd), div2.count(rev)) == (122, 121)
    p6 = div2.Params()
    p6.rev_wires = 6
    assert div2.count(div2.emit(p6)[1]) == 130
    xs = np.arange(1, 131073, dtype=np.uint64)
    ref = run(decl, ops, xs)
    for name, p in (('預設', div2.Params()), ('rev_wires=6', p6)):
        d2, new, _ = build.build(p)
        got = run(d2, new, xs)
        assert (got[0] == xs).all(), f'{name}：x 沒還原'
        assert not got[1].any(), f'{name}：scratch 沒歸零'
        assert np.allclose(got[2], ref[2], atol=1e-12), f'{name}：相位和原電路不同'
        print(f'{name}：x = 1..{len(xs)} 全部還原、scratch 歸零、相位與原電路相同')
    print('selftest 通過')


if __name__ == '__main__':
    main()
