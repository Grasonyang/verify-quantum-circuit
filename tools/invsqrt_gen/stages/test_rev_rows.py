"""rev_rows 的單列測試：正向一列（main_fwd 的 full 列）緊接著它的反算列，應該是恆等（所有線還原、相位 0）。

用小電路、隨機輸入、隨機量測結果，對不同列寬 n 與進位線優先序都跑一次。
用法：.venv/bin/python tools/invsqrt_gen/stages/test_rev_rows.py
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import kickmix as km
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import main_fwd  # noqa: E402
from rev_rows import Seq, emit_row  # noqa: E402


def one(n, wires_order, shots=4096, seed=1, kept=None, kind='full'):
    # full：視窗 n+3 條；ctlcin：n+2 條；ctlinv：n+2 條、除數多一位（最低位不加）
    nw = n + 3 if kind == 'full' else n + 2
    nd = n + 1 if kind == 'ctlinv' else n
    W = list(range(nw))
    ctl = nw
    D = list(range(nw + 1, nw + 1 + nd))
    q0 = nw + 1 + nd
    w3 = [q0, q0 + 1, q0 + 2]
    nq = q0 + 3
    fp = main_fwd.Params(chain=W + [ctl], div=D, first_ctl=ctl, last_ctl=ctl, pair=(w3[0], w3[1]), bit0=10)
    assert main_fwd.plan(fp)[0][0] == kind
    fwd, fbits = main_fwd.emit(fp)
    rev = []
    dbits = D[1:] if kind == 'ctlinv' else D
    emit_row(rev, ctl, W, dbits, fbits[0][1], [w3[i] for i in wires_order], kept, Seq(1000), Seq(500), kind)
    c = km.Circuit('\n'.join(fwd + rev))
    sim = km.Simulator(batch_size=shots, counting_operations=True, debug_print=False, seed=seed)
    rng = np.random.default_rng(seed)
    init = rng.integers(0, 2, (nq, shots)).astype(bool)
    init = init[:q0]
    qs = km.array([km.q(i) for i in range(q0)])
    sim.write_across_shots(qs, init)
    sim.do(c)
    allq = np.asarray(sim.read_across_shots(km.array([km.q(i) for i in range(nq)])))
    ok_x = bool((allq[:q0] == init).all())
    ok_s = not allq[q0:].any()
    ph = [sim.read_shot_phase(i) for i in range(shots)]
    ok_p = all(float(p) % 2 == 0 for p in ph)
    tof = sim.operation_statistics().num_toffoli_like / shots
    return ok_x, ok_s, ok_p, tof, sum(1 for s in rev if s.startswith('CCX'))


def main():
    bad = 0
    cases = [(k, n, wo, None) for k in ('full', 'ctlcin', 'ctlinv') for n in (3, 4, 5, 6, 7)
             for wo in itertools.permutations(range(3))]
    cases += [(k, n, (0, 1, 2), kp) for k in ('full', 'ctlcin', 'ctlinv')
              for n, kp in ((6, (3, 5)), (5, (2,)), (5, (3,)), (4, (2,)))]
    # 註：n=7、kept=(3,5) 用 3 條線排不下（量到 c3、c5 都是 1 時要一次重算 4 個進位），產生器會直接報錯
    for kind, n, wo, kp in cases:
        tag = f'{kind:6} n={n} wires={wo} kept={kp}'
        try:
            ok_x, ok_s, ok_p, tof, ccx = one(n, wo, kept=kp, kind=kind)
        except Exception as ex:  # noqa: BLE001
            print(f'{tag}: 產生失敗 {ex}')
            bad += 1
            continue
        good = ok_x and ok_s and ok_p
        bad += not good
        print(f'{tag}: 還原 {ok_x} 乾淨 {ok_s} 相位 {ok_p}  正+反每 shot Toffoli {tof:.3f}（反算靜態 CCX {ccx}）')
    print('全部通過' if not bad else f'{bad} 組失敗')


if __name__ == '__main__':
    main()
