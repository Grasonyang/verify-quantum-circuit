"""量 kickmix 高階積木的成本：每個積木在幾種大小下建小電路、模擬隨機輸入，
記錄 Toffoli（靜態、每 shot 平均）、額外 qubit、是否用量測式反算（HMR + 條件修補）。

用法：.venv/bin/python tools/kickmix_blocks/bench_blocks.py
輸出：out/kickmix_blocks/blocks.json、blocks.md
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import kickmix as km
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'out' / 'kickmix_blocks'
SHOTS = 256
RNG = random.Random(12345)


def run(name, size, build, expect, note=''):
    """build(b) 建暫存器並放積木，回傳 (inputs, outputs)：
    inputs = {暫存器名: 位元數}，outputs = 要讀回的暫存器名清單。
    expect(vals) 回傳 {暫存器名: 期望值}（vals 是每個輸入暫存器的值）。"""
    b = km.CircuitBuilder()
    inputs, outputs = build(b)
    c = b.finish_circuit()
    regs = c.register_data
    reg_qubits = {q for arr in regs.values() for q in arr}
    st = c.operation_statistics()
    text = str(c)
    sim = km.Simulator(SHOTS, counting_operations=True, seed=RNG.getrandbits(128))
    sim.use_same_registers_as(c)
    shots = []
    for s in range(SHOTS):
        vals = {}
        for r, n in inputs.items():  # n 可為 (位元數, gen(vals))，用來偏向特殊值
            vals[r] = n[1](vals) if isinstance(n, tuple) else RNG.getrandbits(n)
        for r, v in vals.items():
            sim.write_within_shot(r, s, v)
        shots.append(vals)
    sim.do(c)
    ok = True
    for s, vals in enumerate(shots):
        exp = expect(vals)
        for r, v in exp.items():
            if sim.read_within_shot(r, s, out=int) != v:
                ok = False
    # 非暫存器的 qubit 都要回到 0、相位不能被翻
    dirty = any(sim.read_across_shots(km.q(i)).any()
                for i in range(c.num_qubits) if km.q(i) not in reg_qubits)
    phase = bool(sim.read_phase_flipped_across_shots().any())
    shot_t = sim.operation_statistics().num_toffoli_like / SHOTS
    row = dict(
        block=name, size=size,
        toffoli_static=st.num_toffoli_like,
        toffoli_per_shot=round(shot_t, 3),
        extra_qubits=c.num_qubits - len(reg_qubits),
        hmr=st['HMR'] if 'HMR' in st.keys() else 0,
        conditional='if b' in text or 'PUSH_CONDITION' in text,
        correct=ok and not dirty and not phase,
        note=note,
    )
    print(row, flush=True)
    return row


def q(b, n, name):
    return b.create_quantum_register(n, name=name)


def rows():
    R = []
    M = lambda n: (1 << n) - 1

    # 整數加法
    for n in (4, 8, 12, 16, 22):
        def bld(b, n=n):
            a, t = q(b, n, 'a'), q(b, n, 't')
            b.iadd(a, target=t)
            return {'a': n, 't': n}, []
        R.append(run('iadd 量子+量子', n, bld, lambda v, n=n: {'t': (v['t'] + v['a']) & M(n), 'a': v['a']}))
    for n in (4, 8, 12, 16, 22):
        def bld(b, n=n):
            a, t, c = q(b, n, 'a'), q(b, n, 't'), q(b, 1, 'c')
            b.iadd(a, target=t, control=c[0])
            return {'a': n, 't': n, 'c': 1}, []
        R.append(run('iadd 量子+量子，受控', n, bld,
                     lambda v, n=n: {'t': (v['t'] + v['c'] * v['a']) & M(n)}))
    for n in (8, 12, 16, 22):
        k = RNG.getrandbits(n) | 1 | (1 << (n - 1))
        def bld(b, n=n, k=k):
            t = q(b, n, 't')
            b.iadd(k, target=t)
            return {'t': n}, []
        R.append(run('iadd 常數', n, bld, lambda v, n=n, k=k: {'t': (v['t'] + k) & M(n)}, note=f'k={k:#x}'))
    for n in (8, 12, 16, 22):
        k = RNG.getrandbits(n) | 1 | (1 << (n - 1))
        def bld(b, n=n, k=k):
            t, c = q(b, n, 't'), q(b, 1, 'c')
            b.iadd(k, target=t, control=c[0])
            return {'t': n, 'c': 1}, []
        R.append(run('iadd 常數，受控', n, bld, lambda v, n=n, k=k: {'t': (v['t'] + v['c'] * k) & M(n)}))
    # 限制額外 qubit 時，iadd 會換成較省 qubit、較多 Toffoli 的寫法
    for n, extra in ((8, 0), (8, 1), (8, 2), (8, 3), (16, 0), (16, 2), (22, 0), (22, 2), (22, 4)):
        def bld(b, n=n, extra=extra):
            a, t = q(b, n, 'a'), q(b, n, 't')
            b.set_max_qubits(2 * n + extra)
            b.iadd(a, target=t)
            return {'a': n, 't': n}, []
        R.append(run('iadd 量子+量子，限制額外 qubit', n, bld,
                     lambda v, n=n: {'t': (v['t'] + v['a']) & M(n)}, note=f'上限 +{extra}'))
    for n in (8, 16):
        def bld(b, n=n):
            a, t = q(b, n, 'a'), q(b, n, 't')
            b.isub(a, target=t)
            return {'a': n, 't': n}, []
        R.append(run('isub 量子-量子', n, bld, lambda v, n=n: {'t': (v['t'] - v['a']) & M(n)}))
    # invsqrt 參考電路的「加法列」：n 個 AND 進 scratch，加進去，再量測清掉
    for n in (8, 16, 22):
        def bld(b, n=n):
            a, t, c = q(b, n, 'a'), q(b, n, 't'), q(b, 1, 'c')
            s = b.alloc_qubits(n)
            b.init_and(c[0], a, s)
            b.iadd(s, target=t)
            b.del_and(c[0], a, s)
            b.free(s)
            return {'a': n, 't': n, 'c': 1}, []
        R.append(run('加法列（AND+iadd+del_and，參考 invsqrt 寫法）', n, bld,
                     lambda v, n=n: {'t': (v['t'] + v['c'] * v['a']) & M(n)}))

    # 比較
    for n in (4, 8, 12, 16, 22):
        def bld(b, n=n):
            a, r, t = q(b, n, 'a'), q(b, n, 'r'), q(b, 1, 'f')
            b.flip_if_less_than(a, r, target=t[0])
            return {'a': n, 'r': n, 'f': 1}, []
        R.append(run('flip_if_less_than 量子<量子', n, bld, lambda v: {'f': v['f'] ^ int(v['a'] < v['r'])}))
    for n in (8, 12, 16, 22):
        k = RNG.getrandbits(n)
        def bld(b, n=n, k=k):
            a, t = q(b, n, 'a'), q(b, 1, 'f')
            b.flip_if_less_than(a, k, target=t[0])
            return {'a': n, 'f': 1}, []
        R.append(run('flip_if_less_than 量子<常數', n, bld, lambda v, k=k: {'f': v['f'] ^ int(v['a'] < k)}))
    for n in (8, 12, 16):
        def bld(b, n=n):
            a, r, t = q(b, n, 'a'), q(b, n, 'r'), q(b, 1, 'f')
            b.flip_if_greater_than(a, r, target=t[0])
            return {'a': n, 'r': n, 'f': 1}, []
        R.append(run('flip_if_greater_than 量子>量子', n, bld, lambda v: {'f': v['f'] ^ int(v['a'] > v['r'])}))
    for n in (4, 8, 12, 16):
        # 輸入一半機率為 0，才測得到 =0 的分支
        def bld(b, n=n):
            a, t = q(b, n, 'a'), q(b, 1, 'f')
            b.flip_if_equal(a, 0, target=t[0])
            return {'a': (n, lambda v, n=n: 0 if RNG.random() < .5 else RNG.getrandbits(n)), 'f': 1}, []
        R.append(run('flip_if_equal 量子==0（零測試）', n, bld, lambda v: {'f': v['f'] ^ int(v['a'] == 0)}))
    for n in (8, 12):
        def bld(b, n=n):
            a, t = q(b, n, 'a'), q(b, 1, 'f')
            b.x(a)
            b.multi_controlled_x(a, t[0])
            b.x(a)
            return {'a': (n, lambda v, n=n: 0 if RNG.random() < .5 else RNG.getrandbits(n)), 'f': 1}, []
        R.append(run('零測試改用 X + multi_controlled_x', n, bld, lambda v: {'f': v['f'] ^ int(v['a'] == 0)}))
    for n in (12,):
        def bld(b, n=n):
            a, t, c = q(b, n, 'a'), q(b, 1, 'f'), q(b, 1, 'c')
            b.flip_if_equal(a, 0, target=t[0], control=c[0])
            return {'a': (n, lambda v, n=n: 0 if RNG.random() < .5 else RNG.getrandbits(n)), 'f': 1, 'c': 1}, []
        R.append(run('flip_if_equal 量子==0，受控', n, bld, lambda v: {'f': v['f'] ^ int(v['c'] and v['a'] == 0)}))
    for n in (8, 12):
        def bld(b, n=n):
            a, r, t = q(b, n, 'a'), q(b, n, 'r'), q(b, 1, 'f')
            b.flip_if_equal(a, r, target=t[0])
            return {'a': n, 'r': (n, lambda v, n=n: v['a'] if RNG.random() < .5 else RNG.getrandbits(n)), 'f': 1}, []
        R.append(run('flip_if_equal 量子==量子', n, bld, lambda v: {'f': v['f'] ^ int(v['a'] == v['r'])}))

    # 多控制 X
    for k in (2, 3, 5, 8, 12):
        def bld(b, k=k):
            c, t = q(b, k, 'c'), q(b, 1, 't')
            b.multi_controlled_x(c, t[0])
            return {'c': k, 't': 1}, []
        R.append(run('multi_controlled_x', k, bld, lambda v, k=k: {'t': v['t'] ^ int(v['c'] == M(k))}))
    def bld(b):
        a, c, t = q(b, 1, 'a'), q(b, 1, 'c'), q(b, 1, 't')
        b.init_and(a[0], c[0], t[0])
        b.del_and(a[0], c[0], t[0])
        return {'a': 1, 'c': 1}, []
    R.append(run('init_and + del_and', 1, bld, lambda v: {'t': 0}))

    # 查表（QROM）
    for a_bits in (3, 5, 7, 9):
        w = 8
        table = [RNG.getrandbits(w) for _ in range(1 << a_bits)]
        def bld(b, a_bits=a_bits, table=table, w=w):
            ad, t = q(b, a_bits, 'ad'), q(b, w, 't')
            b.init_lookup(table=table, address=ad, target=t)
            return {'ad': a_bits}, []
        R.append(run('init_lookup（w=8）', a_bits, bld, lambda v, table=table: {'t': table[v['ad']]}))
        def bld(b, a_bits=a_bits, table=table, w=w):
            ad, t = q(b, a_bits, 'ad'), q(b, w, 't')
            b.init_lookup(table=table, address=ad, target=t)
            b.del_lookup(table=table, address=ad, target=t)
            return {'ad': a_bits}, []
        R.append(run('init_lookup + del_lookup（w=8）', a_bits, bld, lambda v: {'t': 0}))
    for a_bits in (3, 5, 7, 9):
        def bld(b, a_bits=a_bits):
            ad, t = q(b, a_bits, 'ad'), q(b, 1, 't')
            with b.unary_iteration(ad) as it:
                for val, mq in it:
                    if val % 3 == 0:
                        b.cx(mq, t[0])
            return {'ad': a_bits}, []
        R.append(run('unary_iteration 全掃', a_bits, bld, lambda v: {'t': int(v['ad'] % 3 == 0)}))

    # GF(2^m)
    for m in (4, 8, 12):
        F = km.GF2Field(m)
        def bld(b, m=m):
            l, r, t = q(b, m, 'l'), q(b, m, 'r'), q(b, m, 't')
            b.init_gf2_mul(l, r, target=t)
            return {'l': m, 'r': m}, []
        R.append(run('init_gf2_mul', m, bld, lambda v, F=F: {'t': F.mul(v['l'], v['r'])}))
        def bld(b, m=m):
            l, r, t = q(b, m, 'l'), q(b, m, 'r'), q(b, m, 't')
            b.ixor_gf2_mul(l, r, target=t)
            return {'l': m, 'r': m, 't': m}, []
        R.append(run('ixor_gf2_mul', m, bld, lambda v, F=F: {'t': v['t'] ^ F.mul(v['l'], v['r'])}))
    for m in (8, 12):
        F = km.GF2Field(m)
        def bld(b, m=m):
            l, r, t = q(b, m, 'l'), q(b, m, 'r'), q(b, m, 't')
            b.init_gf2_mul(l, r, target=t)
            b.del_gf2_mul(l, r, target=t)
            return {'l': m, 'r': m}, []
        R.append(run('init_gf2_mul + del_gf2_mul', m, bld, lambda v: {'t': 0}))
        def bld(b, m=m):
            l, r, t, c = q(b, m, 'l'), q(b, m, 'r'), q(b, m, 't'), q(b, 1, 'c')
            b.ixor_gf2_mul(l, r, target=t, control=c[0])
            return {'l': m, 'r': m, 't': m, 'c': 1}, []
        R.append(run('ixor_gf2_mul，受控', m, bld,
                     lambda v, F=F: {'t': v['t'] ^ (F.mul(v['l'], v['r']) if v['c'] else 0)}))
        def bld(b, m=m):
            l, r = q(b, m, 'l'), q(b, m, 'r')
            ratio, sc = b.init_gf2_div_with_scaffold(l, r)
            b.del_gf2_div_with_scaffold(l, r, target=ratio, scaffold=sc)
            return {'l': m, 'r': m}, []
        R.append(run('div_with_scaffold（init+del）', m, bld, lambda v: {}))
        def bld(b, m=m):
            x, t = q(b, m, 'x'), q(b, m, 't')
            b.init_gf2_inverse(x, target=t)
            return {'x': (m, lambda v, m=m: 0 if RNG.random() < .1 else RNG.getrandbits(m))}, []
        R.append(run('init_gf2_inverse', m, bld, lambda v, F=F: {'t': F.invert(v['x']) if v['x'] else 0}))
        def bld(b, m=m):
            x, t = q(b, m, 'x'), q(b, m, 't')
            b.init_gf2_inverse(x, target=t)
            b.del_gf2_inverse(x, target=t)
            return {'x': m}, []
        R.append(run('init_gf2_inverse + del_gf2_inverse', m, bld, lambda v: {'t': 0}))
        def bld(b, m=m):
            x, t = q(b, m, 'x'), q(b, m, 't')
            _, sc = b.init_gf2_inverse_with_scaffold(x, target=t)
            b.del_gf2_inverse_with_scaffold(x, target=t, scaffold=sc)
            return {'x': m}, []
        R.append(run('inverse_with_scaffold（init+del）', m, bld, lambda v: {'t': 0},
                     note='鷹架保留到 del，期間多佔 qubit'))
        def bld(b, m=m):
            l, r, t = q(b, m, 'l'), q(b, m, 'r'), q(b, m, 't')
            b.init_gf2_div(l, r, target=t)
            return {'l': m, 'r': m}, []
        R.append(run('init_gf2_div', m, bld,
                     lambda v, F=F: {'t': F.div(v['l'], v['r']) if v['r'] else 0}))
        def bld(b, m=m):
            l, r, t = q(b, m, 'l'), q(b, m, 'r'), q(b, m, 't')
            mk = b.create_classical_register(m, name='mk')
            b.gf2_phase_by_product(l, r, mask=mk)
            return {'l': m, 'r': m}, []
        R.append(run('gf2_phase_by_product（遮罩=0）', m, bld, lambda v: {},
                     note='只驗 0 Toffoli；遮罩全 0 時相位不變'))
        k = RNG.randrange(2, 1 << m)
        def bld(b, m=m, k=k):
            t = q(b, m, 't')
            b.gf2_imul(k, target=t)
            return {'t': m}, []
        R.append(run('gf2_imul 常數', m, bld, lambda v, F=F, k=k: {'t': F.mul(v['t'], k)}))

    # 受控旋轉（invsqrt 正規化用）
    for n in (8, 22):
        def bld(b, n=n):
            t, c = q(b, n, 't'), q(b, 1, 'c')
            b.left_rotate(t, 1, control=c[0])
            return {'t': n, 'c': 1}, []
        rot = lambda x, n: ((x << 1) | (x >> (n - 1))) & M(n)
        R.append(run('left_rotate 1，受控', n, bld,
                     lambda v, n=n, rot=rot: {'t': rot(v['t'], n) if v['c'] else v['t']}))
    for n, s in ((8, 3), (22, 5)):
        def bld(b, n=n, s=s):
            t, sh = q(b, n, 't'), q(b, s, 'sh')
            b.left_rotate(t, sh)
            return {'t': n, 'sh': s}, []
        def exp(v, n=n):
            x, k = v['t'], v['sh'] % n
            return {'t': ((x << k) | (x >> (n - k))) & M(n) if k else x}
        R.append(run('left_rotate 量子位移量', n, bld, exp, note=f'位移暫存器 {s} 位元'))
    return R


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R = rows()
    (OUT / 'blocks.json').write_text(json.dumps(R, ensure_ascii=False, indent=1))
    lines = ['| 積木 | 大小 | Toffoli（靜態） | Toffoli／shot | 額外 qubit | HMR | 條件修補 | 驗證 | 備註 |',
             '|---|---:|---:|---:|---:|---:|---|---|---|']
    for r in R:
        lines.append(f"| {r['block']} | {r['size']} | {r['toffoli_static']} | {r['toffoli_per_shot']} | "
                     f"{r['extra_qubits']} | {r['hmr']} | {'有' if r['conditional'] else '無'} | "
                     f"{'過' if r['correct'] else '**錯**'} | {r['note']} |")
    (OUT / 'blocks.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
