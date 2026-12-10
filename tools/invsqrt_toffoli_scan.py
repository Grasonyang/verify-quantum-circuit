"""找 invsqrt 電路裡「多餘」的 Toffoli（issue #16）。

對每個 CCX / CCZ / CSWAP，在它執行的那些 shot 上看它的非線性部分：
  CCX a b t    → a∧b
  CCZ a b c    → a∧b∧c
  CSWAP c a b  → c∧(a⊕b)
如果這個值
  - 一直是 0：整條拿掉
  - 一直是 1：換成 X / Z / SWAP
  - 等於其他 qubit 的 XOR（加常數）：換成 CX，不用 Toffoli
就印出來，並估計每 shot 省多少 Toffoli。

條件（「if b」和 PUSH_CONDITION 區塊）有算進去：只看真的會執行的 shot。
只是取樣（預設 4096 個 x），找到的候選要再用全部 x 驗證。

用法：
  .venv/bin/python tools/invsqrt_toffoli_scan.py 電路.kmb
"""

import argparse
import io
import math
import random

import kickmix as km
import numpy as np

WIDTH = 22
MAX_X = 3 * (2**10 - 2) ** 2


def read_body(path):
    circuit = km.Circuit.from_file(str(path))
    text = io.StringIO()
    circuit.to_file(text, format="kmx")
    body = [line for line in text.getvalue().splitlines()
            if line.strip() and not line.startswith(("REGISTER", "APPEND_TO_REGISTER"))]
    return circuit, body


def sample_x(n, seed):
    """邊界值、2 的次方附近、log 均勻、均勻。"""
    rng = random.Random(seed)
    xs = [1, 2, 3, 4, 5, 484, MAX_X, MAX_X - 1]
    for k in range(1, WIDTH):
        xs += [v for v in (2**k - 1, 2**k, 2**k + 1) if 1 <= v <= MAX_X]
    while len(xs) < n // 2:
        xs.append(int(2 ** rng.uniform(0, math.log2(MAX_X))))
    while len(xs) < n:
        xs.append(rng.randint(1, MAX_X))
    return np.array(xs[:n], dtype=np.uint64)


def affine_combination(target, vectors, mask):
    """target 是不是 vectors（加上全 1 向量）的 XOR？只看 mask 裡的 shot。

    向量都是 bit-packed 的整數（第 i 個 bit = 第 i 個 shot）。
    是的話回傳用到的名稱 list，不是就回傳 None。
    """
    basis = {}  # 最低位的 1 → (向量, 由哪些名稱組成)
    for name, v in list(vectors) + [("1", mask)]:
        v &= mask
        used = {name}
        while v:
            low = v & -v
            if low not in basis:
                basis[low] = (v, used)
                break
            bv, bu = basis[low]
            v ^= bv
            used = used ^ bu
    v = target & mask
    used = set()
    while v:
        low = v & -v
        if low not in basis:
            return None
        bv, bu = basis[low]
        v ^= bv
        used ^= bu
    return sorted(used, key=str)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("circuit")
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    circuit, body = read_body(args.circuit)
    xs = sample_x(args.shots, args.seed)
    n = len(xs)
    every_shot = (1 << n) - 1
    sim = km.Simulator(batch_size=n, seed=args.seed)
    bits = (xs[None, :] >> np.arange(WIDTH, dtype=np.uint64)[:, None]) & 1 == 1
    sim.write_across_shots(km.array([km.q(i) for i in range(WIDTH)]), bits)
    all_qubits = km.array([km.q(i) for i in range(circuit.num_qubits)])

    conditions = []  # PUSH_CONDITION 的堆疊：每層是「會執行的 shot」
    total = 0.0
    saving = 0.0
    found = 0
    for index, line in enumerate(body):
        op = line.split()[0]
        mask = every_shot
        for m in conditions:
            mask &= m
        if " if " in line:
            bit = int(line.rsplit(" if ", 1)[1][1:])
            mask &= sim.read_across_shots(km.b(bit), out=int)

        if op == "PUSH_CONDITION":
            conditions.append(mask)
        elif op == "POP_CONDITION":
            conditions.pop()
        elif op in ("CCX", "CCZ", "CSWAP") and mask:
            q = [int(p[1:]) for p in line.split()[1:4]]
            values = sim.read_across_shots(all_qubits, out=int)
            a, b, c = values[q[0]], values[q[1]], values[q[2]]
            if op == "CCX":
                part, skip = a & b, {q[2]}
            elif op == "CCZ":
                part, skip = a & b & c, set()
            else:
                part, skip = a & (b ^ c), set()
            freq = bin(mask).count("1") / n  # 每 shot 平均執行幾次
            total += freq
            part &= mask
            if part == 0:
                kind = "一直是 0"
            elif part == mask:
                kind = "一直是 1"
            else:
                others = [(f"q{j}", values[j]) for j in range(circuit.num_qubits) if j not in skip]
                combo = affine_combination(part, others, mask)
                kind = None if combo is None else "= " + " ⊕ ".join(combo)
            if kind:
                found += 1
                saving += freq
                print(f"  指令 {index:6}  每 shot {freq:.3f} 次  {kind:24}  {line}")
        sim.do(km.Circuit(line))

    print(f"Toffoli 類指令每 shot 平均執行 {total:.1f} 次（取樣 {n} 個 x）")
    print(f"可換掉的有 {found} 條，每 shot 最多省 {saving:.2f} 個 Toffoli")


if __name__ == "__main__":
    main()
