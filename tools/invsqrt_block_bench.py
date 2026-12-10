"""invsqrt 新架構的區塊成本實測（issue #27）。

用 kickmix 真的建出小電路，模擬隨機輸入確認算對，再用 operation_statistics 量每 shot 的 Toffoli
與 qubit 數。用 set_max_qubits 限制 ancilla 數，看「多給幾個 qubit 能省多少 Toffoli」。

區塊：
  add       w-bit 量子加法（Gidney，量測反算），ancilla 0..w
  ctl_add   受控 w-bit 加法
  div       非回復（non-restoring）長除法：n-bit 除數、每輪一次 (n+1)-bit 加減，驗證商 = floor
  sqrt      非回復逐位開根號（每輪一次加減，寬度隨位數成長），驗證根 = isqrt
  square    截斷平方（只留 ≥ 2^cut 的欄，參考電路 _square 的做法）
  bij       方案二：奇數除數的雙射步 R ↦ 2R mod s（減一次 + 受控加一次）
  shift     受控左移（CSWAP），正規化用

用法：
  .venv/bin/python tools/invsqrt_block_bench.py              # 全部，印表
  .venv/bin/python tools/invsqrt_block_bench.py add div sqrt # 只跑部分

記憶體很小（每個電路幾十個 qubit、幾百 shot）。
"""

import argparse
import math
import random
import sys

import kickmix as km
import numpy as np

SHOTS = 256


# ---------------------------------------------------------------- 共用


def to_bits(values, width):
    values = np.asarray(values, dtype=np.uint64)
    return (values[None, :] >> np.arange(width, dtype=np.uint64)[:, None]) & 1 == 1


def from_bits(bits):
    bits = np.asarray(bits)
    return (bits.astype(np.uint64) << np.arange(len(bits), dtype=np.uint64)[:, None]).sum(axis=0)


def signed(values, width):
    values = np.asarray(values, dtype=np.int64)
    return np.where(values >= 1 << (width - 1), values - (1 << width), values)


def run(builder_fn, inputs, max_qubits=None, seed=1):
    """建電路、模擬。builder_fn(b) 回傳 (輸入暫存器 list, 輸出暫存器 dict)。

    inputs：和輸入暫存器同順序的整數陣列。回傳 (每 shot Toffoli, qubit 數, 輸出 dict)。
    """
    b = km.CircuitBuilder()
    if max_qubits is not None:
        b.set_max_qubits(max_qubits)
    ins, outs = builder_fn(b)
    circuit = b.finish_circuit()
    shots = len(inputs[0])
    sim = km.Simulator(batch_size=shots, counting_operations=True, debug_print=False, seed=seed)
    for reg, vals in zip(ins, inputs):
        sim.write_across_shots(reg, to_bits(vals, len(reg)))
    sim.do(circuit)
    tof = sim.operation_statistics().num_toffoli_like / shots
    values = {name: from_bits(sim.read_across_shots(reg)) for name, reg in outs.items()}
    return tof, circuit.num_qubits, values


def budget_sweep(make, extras):
    """同一個區塊在不同 ancilla 數 e 下的 Toffoli；預算不夠建不出來就記 None。"""
    out = []
    for e in extras:
        try:
            out.append((e, make(e)))
        except ValueError as ex:
            if not any(w in str(ex) for w in ("qubit", "ancilla", "workspace")):
                raise
            out.append((e, None))
    return out


# ---------------------------------------------------------------- 加法


def bench_add(w, extra, control=False, rng=None):
    rng = rng or random.Random(1)
    a = [rng.randrange(1 << w) for _ in range(SHOTS)]
    c = [rng.randrange(2) for _ in range(SHOTS)]
    t = [rng.randrange(1 << w) for _ in range(SHOTS)]

    def build(b):
        tgt, src = b.alloc_qubits(w), b.alloc_qubits(w)
        ins = [tgt, src]
        ctl = True
        if control:
            ctl_reg = b.alloc_qubits(1)
            ins.append(ctl_reg)
            ctl = ctl_reg[0]
        b.iadd(src, target=tgt, control=ctl)
        return ins, {"t": tgt}

    data = 2 * w + (1 if control else 0)
    tof, nq, out = run(build, [t, a] + ([c] if control else []), max_qubits=data + extra)
    want = [(ti + ai * (ci if control else 1)) % (1 << w) for ti, ai, ci in zip(t, a, c)]
    assert list(out["t"]) == want, "加法算錯"
    return tof


# ---------------------------------------------------------------- 非回復長除法


def nr_divide(b, dividend_bits, s_reg, rounds):
    """非回復長除法：被除數位元（MSB 先，不足的補 0）除以 s，回傳 (商位元 MSB 先, 餘數暫存器)。

    R 有 n+1 bit（二補數，R ∈ [−s, s)）。每輪：R ← 2R + b（rotate，底位清掉舊的號位再放 b），
    上一輪 R ≥ 0 就減 s、否則加 s（用 ~(~R + s) = R − s，控制位只是 CX，免費），
    商位 = 新 R ≥ 0。每輪只有一次 (n+1)-bit 加法。
    """
    n = len(s_reg)
    R = b.alloc_qubits(n + 1)
    quotient = []
    prev = None  # 上一輪的商位（1 表示 R ≥ 0）；第一輪 R = 0 ≥ 0
    for t in range(rounds):
        b.left_rotate(R, 1)
        # 底位現在是舊的號位 = not prev，清成 0
        if prev is not None:
            b.x(R[0])
            b.cx(prev, R[0])
        if t < len(dividend_bits):
            b.cx(dividend_bits[t], R[0])
        if prev is None:
            b.x(R)
            b.iadd(s_reg, target=R)
            b.x(R)
        else:
            b.cx(prev, R)
            b.iadd(s_reg, target=R)
            b.cx(prev, R)
        q = b.alloc_qubits(1)[0]
        b.cx(R[n], q)
        b.x(q)
        quotient.append(q)
        prev = q
    return quotient, R


def bench_div(n, rounds, extra, d_bits=0, rng=None):
    """n-bit 除數（最高位為 1）、被除數 d_bits 位（0 表示被除數是常數 1 放在第一輪）。"""
    rng = rng or random.Random(2)
    s = [rng.randrange(1 << (n - 1), 1 << n) for _ in range(SHOTS)]
    if d_bits:
        d = [rng.randrange(1 << d_bits) for _ in range(SHOTS)]
    else:
        d = [1] * SHOTS
    width = max(d_bits, 1)

    def build(b):
        s_reg = b.alloc_qubits(n)
        d_reg = b.alloc_qubits(width)
        bits = [d_reg[i] for i in reversed(range(width))]
        q, R = nr_divide(b, bits, s_reg, rounds)
        return [s_reg, d_reg], {"q": km.array(list(reversed(q)))}

    data = n + width + (n + 1) + rounds
    tof, nq, out = run(build, [s, d], max_qubits=data + extra)
    # 商 = floor(d·2^(rounds − width) / s)；要求 d < s·2^(width)，常數 1 < s 一定成立
    want = [(di << (rounds - width)) // si for di, si in zip(d, s)]
    got = [int(v) for v in out["q"]]
    assert got == want, f"除法算錯：{got[:4]} vs {want[:4]}"
    return tof / rounds


# ---------------------------------------------------------------- 非回復開根號


def bench_sqrt(m_bits, digits, extra, inplace=False, rng=None):
    """m 有 m_bits 位（最高的一對不全為 0），求 digits 位的 floor 根。回傳 (Toffoli, qubit 數)。

    R 的寬度隨位數成長：第 j 輪只在 j+4 個 qubit 上做加減（上面的位元都是號位的拷貝，
    用 CX 清掉再釋放），所以每輪的加法寬度 ≈ j + 4。
    inplace：直接拿 m 的位元當 R 的新低位（m 被吃掉），多出來的 qubit 釋放後給根的位元用；
    qubit 數就是「就地開根號」真正要的數字，budget 是 m_bits + 4 + extra。
    """
    rng = rng or random.Random(3)
    lo = 1 << (m_bits - 2)
    ms = [rng.randrange(lo, 1 << m_bits) for _ in range(SHOTS)]

    def build(b):
        m = b.alloc_qubits(m_bits)
        one = b.alloc_qubits(1)[0]
        b.x(one)
        R = []  # LSB 先
        Q = []  # 根的位元，LSB 先
        prev = None
        for j in range(digits):
            # R ← 4R + 下兩個 m 位元：在底部加兩個新 qubit（拷貝 m 的位元）
            pos = m_bits - 2 * (j + 1)
            if inplace:
                low = [m[pos], m[pos + 1]]
            else:
                low = b.alloc_qubits(2)
                b.cx(m[pos], low[0])
                b.cx(m[pos + 1], low[1])
            R = [low[0], low[1]] + R
            # 號位延伸：需要 j+4 bit（|R| ≤ 2^(j+2)），不夠就補一個號位拷貝
            need = j + 4
            while len(R) < need:
                ext = b.alloc_qubits(1)[0]
                if len(R) > 2:
                    b.cx(R[-1], ext)
                R.append(ext)
            Rr = km.array(R)
            # 運算元 T = 4Q + 1 + 2·(R<0)：R ≥ 0 減 4Q+1，R < 0 加 4Q+3
            if prev is None:
                op = km.array([one])
                b.x(Rr)
                b.iadd(op, target=Rr)
                b.x(Rr)
            else:
                notprev = b.alloc_qubits(1)[0]
                b.cx(prev, notprev)
                b.x(notprev)
                op = km.array([one, notprev] + Q)
                b.cx(prev, Rr)
                b.iadd(op, target=Rr)
                b.cx(prev, Rr)
                b.x(notprev)
                b.cx(prev, notprev)
                b.free(km.array([notprev]))
            q = b.alloc_qubits(1)[0]
            b.cx(R[-1], q)
            b.x(q)
            Q = [q] + Q
            prev = q
            # 結果 |R| ≤ 2^(j+2)：最高位若是多餘的號位拷貝就清掉
            while len(R) > j + 4:
                b.cx(R[-2], R[-1])
                b.free(km.array([R.pop()]))
        return [m], {"q": km.array(Q)}

    # 資料峰值：m、常數 1、R（最多 digits+5）、根 digits 位、not prev 1 位
    data = m_bits + 4 if inplace else m_bits + 1 + (digits + 5) + digits + 1
    tof, nq, out = run(build, [ms], max_qubits=data + extra)
    want = [math.isqrt(v >> (m_bits - 2 * digits)) for v in ms]
    got = [int(v) for v in out["q"]]
    assert got == want, f"開根號算錯：{got[:4]} vs {want[:4]}"
    return tof, nq


# ---------------------------------------------------------------- 截斷平方 / 乘法


def bench_square(w, cut, extra, rng=None):
    """w-bit 無號數的平方，只留權重 ≥ 2^cut 的欄（截斷，值是 floor 附近）。回傳 (Toffoli, 輸出寬)。"""
    rng = rng or random.Random(4)
    a = [rng.randrange(1 << w) for _ in range(SHOTS)]
    out_w = 2 * w - cut

    def build(b):
        x = b.alloc_qubits(w)
        acc = b.alloc_qubits(out_w)
        scratch = b.alloc_qubits(out_w)
        # 對角項 x_i·x_i = x_i（權重 2^(2i)），交叉項 2·x_i·x_j（權重 2^(i+j+1)）；
        # 每一列：AND 進 scratch → 加到 acc → 量測反算 AND（不花 Toffoli）
        for i in range(w):
            terms = [(x[j], i + j + 1 - cut) for j in range(i + 1, w) if i + j + 1 >= cut]
            if 2 * i >= cut:
                terms.append((None, 2 * i - cut))
            if not terms:
                continue
            idx = [k for _, k in terms]
            low = min(idx)
            srcs = [q for q, _ in terms if q is not None]
            prods = [scratch[k] for q, k in terms if q is not None]
            if srcs:
                b.init_and(x[i], km.array(srcs), km.array(prods))
            if 2 * i >= cut:
                b.cx(x[i], scratch[2 * i - cut])
            b.iadd(scratch[low:out_w], target=acc[low:])
            if 2 * i >= cut:
                b.cx(x[i], scratch[2 * i - cut])
            if srcs:
                b.del_and(x[i], km.array(srcs), km.array(prods))
        return [x], {"acc": acc}

    tof, nq, out = run(build, [a], max_qubits=w + 2 * out_w + extra)
    exact = [(v * v) >> cut for v in a]
    got = [int(v) for v in out["acc"]]
    err = max(e - g for e, g in zip(exact, got))
    assert 0 <= min(e - g for e, g in zip(exact, got)) and err <= w, "截斷平方誤差超出預期"
    return tof, out_w


def bench_mul(wa, wb, cut, extra, rng=None):
    """wa-bit × wb-bit 無號乘法，只留權重 ≥ 2^cut 的欄。回傳 (Toffoli, 輸出寬)。"""
    rng = rng or random.Random(6)
    a = [rng.randrange(1 << wa) for _ in range(SHOTS)]
    c = [rng.randrange(1 << wb) for _ in range(SHOTS)]
    out_w = wa + wb - cut

    def build(b):
        x = b.alloc_qubits(wa)
        y = b.alloc_qubits(wb)
        acc = b.alloc_qubits(out_w)
        scratch = b.alloc_qubits(out_w)
        for i in range(wa):
            terms = [(y[j], i + j - cut) for j in range(wb) if i + j >= cut]
            if not terms:
                continue
            low = min(k for _, k in terms)
            srcs = km.array([q for q, _ in terms])
            prods = km.array([scratch[k] for _, k in terms])
            b.init_and(x[i], srcs, prods)
            b.iadd(scratch[low:out_w], target=acc[low:])
            b.del_and(x[i], srcs, prods)
        return [x, y], {"acc": acc}

    tof, nq, out = run(build, [a, c], max_qubits=wa + wb + 2 * out_w + extra)
    diffs = [((u * v) >> cut) - int(g) for u, v, g in zip(a, c, out["acc"])]
    assert 0 <= min(diffs) and max(diffs) <= wa, "截斷乘法誤差超出預期"
    return tof, out_w


# ---------------------------------------------------------------- 方案二：奇數除數雙射步


def bench_bij(n, extra, rng=None):
    """R ∈ [0, s)，s 奇數：R' = 2R mod s，商位 = R' 的最低位（不用另外存）。回傳每步 Toffoli。"""
    rng = rng or random.Random(5)
    s = [rng.randrange(1 << (n - 1), 1 << n) | 1 for _ in range(SHOTS)]
    r = [rng.randrange(si) for si in s]

    def build(b):
        s_reg = b.alloc_qubits(n)
        R = b.alloc_qubits(n + 2)  # 多兩位：2R 與號位
        b.left_rotate(R, 1)  # 頂端的 0 轉到底部 → 2R
        b.isub(s_reg, target=R)  # 2R − s
        sign = R[n + 1]
        b.iadd(s_reg, target=R[:n + 1], control=sign)  # 負的就加回 s（號位另外清）
        # 現在 R' ∈ [0, s)，低 n+1 位正確；號位 = not（R' 最低位），清成 0
        b.x(sign)
        b.cx(R[0], sign)
        return [s_reg, R], {"r": R}

    tof, nq, out = run(build, [s, r], max_qubits=2 * n + 2 + extra)
    want = [(2 * ri) % si for ri, si in zip(r, s)]
    got = [int(v) for v in out["r"]]
    assert got == want, f"雙射步算錯：{got[:4]} vs {want[:4]}"
    return tof


# ---------------------------------------------------------------- 受控平移


def bench_shift(width, amount):
    """受控左移 amount 位（低位補進來的是 0）的 CSWAP 數：kickmix 的 left_rotate(control)。"""
    b = km.CircuitBuilder()
    reg = b.alloc_qubits(width)
    c = b.alloc_qubits(1)[0]
    b.left_rotate(reg, amount, control=c)
    return b.finish_circuit().operation_statistics().num_toffoli_like


# ---------------------------------------------------------------- 主程式


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("blocks", nargs="*", default=["add", "ctl_add", "div", "sqrt", "square",
                                                       "bij", "shift"])
    args = parser.parse_args()

    if "add" in args.blocks:
        print("== add：w-bit 量子加法，ancilla 數 e → 每次 Toffoli ==")
        for w in (7, 8, 9, 10, 11, 13, 16, 22):
            row = [(e, bench_add(w, e)) for e in (0, 1, 2, 3, 4, 6, 8, w)]
            print(f"  w={w:2}  " + "  ".join(f"e{e}:{t:4.1f}" for e, t in row))
    if "ctl_add" in args.blocks:
        print("== ctl_add：受控 w-bit 加法 ==")
        for w in (8, 10, 13):
            row = budget_sweep(lambda e, w=w: bench_add(w, e, control=True), (0, 2, 4, w))
            print(f"  w={w:2}  " + "  ".join(f"e{e}:{t:4.1f}" if t else f"e{e}:--" for e, t in row))
    if "div" in args.blocks:
        print("== div：非回復長除法，每輪 Toffoli（n-bit 除數，每輪一次 (n+1)-bit 加減）==")
        for n in (7, 8, 10):
            row = budget_sweep(lambda e, n=n: bench_div(n, 12, e), (0, 1, 2, 3, 4, n + 1))
            print(f"  n={n:2}  " + "  ".join(f"e{e}:{t:4.2f}" if t else f"e{e}:--" for e, t in row))
        t = bench_div(7, 22, 8, d_bits=17)
        print(f"  量子被除數（17 bit ÷ 7 bit，22 輪，ancilla 8）：每輪 {t:.2f}")
    if "sqrt" in args.blocks:
        print("== sqrt：非回復逐位開根號（整段 Toffoli）==")
        for m_bits, digits, label in ((16, 8, "7-bit 四捨五入要的 8 位根（m>>6，16 bit）"),
                                      (18, 9, "19ac00a3 的 9 位根 s[2..10]（m>>4，18 bit）"),
                                      (22, 11, "19ac00a3 那種 11 位根（22 bit）")):
            row = budget_sweep(lambda e, m_bits=m_bits, digits=digits: bench_sqrt(m_bits, digits, e)[0],
                               (0, 2, 4, 8, 16))
            print(f"  {label}：" + "  ".join(f"e{e}:{t:5.1f}" if t else f"e{e}:--" for e, t in row))
        for m_bits, digits in ((18, 9), (22, 11)):
            row = budget_sweep(lambda e, m_bits=m_bits, digits=digits:
                               bench_sqrt(m_bits, digits, e, inplace=True), (0, 2, 4, 6, 8, 12))
            print(f"  就地版 {digits} 位根（{m_bits} bit）：" + "  ".join(
                f"e{e}:{t[0]:5.1f}/{t[1]}q" if t else f"e{e}:--" for e, t in row))
    if "square" in args.blocks:
        print("== square：截斷平方 ==")
        for w, cut in ((13, 11), (13, 0), (7, 0)):
            t, ow = bench_square(w, cut, 16)
            print(f"  {w}-bit 平方，丟掉 2^{cut} 以下 → {ow} bit：{t:.1f} Toffoli（ancilla 充足）")
        t, ow = bench_mul(15, 8, 12, 16)
        print(f"  15×8-bit 乘法，丟掉 2^12 以下 → {ow} bit：{t:.1f} Toffoli（ancilla 充足）")
    if "bij" in args.blocks:
        print("== bij：方案二奇數除數雙射步 R ↦ 2R mod s，每步 Toffoli ==")
        for n in (7,):
            row = budget_sweep(lambda e, n=n: bench_bij(n, e), (0, 2, 4, 8))
            print(f"  n={n}  " + "  ".join(f"e{e}:{t:4.1f}" if t else f"e{e}:--" for e, t in row))
    if "shift" in args.blocks:
        print("== shift：受控左移的 CSWAP 數（kickmix left_rotate）==")
        for amount in (1, 2, 4, 8, 16):
            print(f"  22-bit 左移 {amount:2}：{bench_shift(22, amount)} CSWAP")


if __name__ == "__main__":
    sys.exit(main())
