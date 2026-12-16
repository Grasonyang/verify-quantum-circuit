"""u² 段的替身（不是 e7528 的真線）：h 位 ±1 數字的 u，把精確的 u² 算進 2h 位累加器，量 Toffoli 與線數。

做法和電路的二階項同一類：u = Σ d_j 2^j（線值 1 → +1、0 → −1），
u_{<i+1}² = u_{<i}² + 4^i + 2^{i+1} d_i u_{<i}。累加器一直存 u_{<i+1}²（非負、不會溢位），
第 i 列在視窗 A[i+1 .. 2i+2] 加 1 + 2·(B ⊕ ¬d_i)（B = u 的低 i 位的二進位）；每列少加的常數 4^i
累積成 K = Σ 4^i，最後累加器 = u² + K（真電路裡常數併進 N 的常數，免費）。
取補數用 CX d、X（免費），進位輸入就是視窗最低位本身，最高位只 XOR，
所以第 i 列 i 個 Toffoli（MAJ 串、進位量測丟掉、相位留給反算，和真電路正向一樣），兩條進位線。
沒做：截斷、c2 係數、併進主除法的鏈。所以只能比「h = 10 → 12 多幾個 Toffoli、多幾條線」。
用法：.venv/bin/python tools/invsqrt_gen/q35/usq_standin.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import kickmix as km
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'tools' / 'invsqrt_gen'))
from div2 import Emit, Pool, f_maj  # noqa: E402


def emit(h):
    U = list(range(h))
    A = list(range(h, 3 * h + 1))
    pair = (3 * h + 1, 3 * h + 2)
    e = Emit()
    bits = Pool([], [100])
    e.x(A[0])                                   # u_{<1}² = 1
    for i in range(1, h):
        d = U[i]
        W = A[i + 1:2 * i + 3]
        ops = U[:i]
        for q in ops:
            e.cx(d, q); e.x(q)                  # B ⊕ ¬d
        c = W[0]
        for j in range(1, i + 1):
            out = pair[j % 2]
            f_maj(e, c, ops[j - 1], W[j], out)
            if j >= 2:
                e.hmr(c, bits.take())
            c = out
        e.cx(c, W[i + 1])
        e.hmr(c, bits.take())
        e.x(W[0])
        for q in ops:
            e.x(q); e.cx(d, q)
    return e.lines, 3 * h + 3


def run(h):
    lines, nq = emit(h)
    n = 1 << h
    sim = km.Simulator(batch_size=n, counting_operations=True, debug_print=False, seed=1)
    v = np.arange(n, dtype=np.uint64)
    sim.write_across_shots(km.array([km.q(i) for i in range(h)]),
                           (v[None, :] >> np.arange(h, dtype=np.uint64)[:, None]) & 1 == 1)
    sim.do(km.Circuit('\n'.join(lines)))
    out = np.asarray(sim.read_across_shots(km.array([km.q(i) for i in range(nq)])))
    acc = (out[h:3 * h + 1].astype(object) * np.array([1 << j for j in range(2 * h + 1)], dtype=object)[:, None]).sum(axis=0)
    K = sum(4 ** i for i in range(1, h))
    uval = [sum((1 if (x >> j) & 1 else -1) << j for j in range(h)) for x in range(n)]
    ok = all(int(acc[x]) - K == uval[x] ** 2 for x in range(n))
    u_back = all(out[:h, x].tolist() == [bool((x >> j) & 1) for j in range(h)] for x in range(n))
    clean = not out[3 * h + 1:].any()
    st = sim.operation_statistics()
    return {'h': h, 'qubits': nq, 'toffoli_per_shot': st.num_toffoli_like / n,
            'static_ccx': sum(1 for s in lines if s.startswith('CCX')), 'all_inputs': n,
            'acc_equals_u2': ok, 'u_restored': u_back, 'carries_clean': clean}


if __name__ == '__main__':
    res = [run(h) for h in (8, 10, 12)]
    for r in res:
        print(json.dumps(r, ensure_ascii=False))
    out = ROOT / 'out' / 'invsqrt_gen' / 'q35' / 'usq_standin.json'
    out.write_text(json.dumps(res, indent=1))
