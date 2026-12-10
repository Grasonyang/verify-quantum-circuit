"""invsqrt 電路的 qubit 角色辨識（issue #16）。

在指定的指令編號停下來，對每個 qubit 猜「它現在存的是什麼」：
拿它在各 shot 的值，去比對一堆已知的位元函數：
  x[i]      輸入
  k[i]、m[i] 正規化：m = x·4^k，m ∈ [2^20, 2^22)
  s[i]、r[i] 開根號：s = isqrt(m)，r = m − s²
  y[i]      y = floor(2^43 / sqrt(m))（相位值的尾數，33 bit）
  v[i]      v = floor(2^36 / sqrt(x))（最後要轉的相位，單位 2^-36 圈）
完全相同就印名字（~ 表示反相）；都不同就印最像的那個和吻合比例，例如 y[20](0.97)。

用法：
  .venv/bin/python tools/invsqrt_qubit_roles.py 電路.kmb 5631,10577,13493
  .venv/bin/python tools/invsqrt_qubit_roles.py 電路.kmb 13493 --shots 8192

只是取樣比對（預設 4096 個 x），不是證明。記憶體很小。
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
    """讀電路，回傳 (Circuit, 指令行的 list)；REGISTER 宣告不算指令。"""
    circuit = km.Circuit.from_file(str(path))
    text = io.StringIO()
    circuit.to_file(text, format="kmx")
    body = [line for line in text.getvalue().splitlines()
            if line.strip() and not line.startswith(("REGISTER", "APPEND_TO_REGISTER"))]
    return circuit, body


def sample_x(n, seed):
    """一半均勻、一半 log 均勻（小 x 才抽得到），加上幾個邊界值。"""
    rng = random.Random(seed)
    xs = [1, 2, 3, 4, 5, 484, MAX_X, MAX_X - 1]
    while len(xs) < n // 2:
        xs.append(rng.randint(1, MAX_X))
    while len(xs) < n:
        xs.append(int(2 ** rng.uniform(0, math.log2(MAX_X))))
    return np.array(xs, dtype=np.uint64)


def known_bits(xs):
    """每個候選位元函數在各 shot 的值：dict 名稱 → bool 陣列。"""
    table = {}

    def add(name, values, nbits):
        for i in range(nbits):
            table[f"{name}[{i}]"] = np.array([(v >> i) & 1 for v in values], dtype=bool)

    xs = [int(v) for v in xs]
    ks, ms = [], []
    for x in xs:
        k = 0
        while x * 4**k < 2**20:
            k += 1
        ks.append(k)
        ms.append(x * 4**k)
    ss = [math.isqrt(m) for m in ms]
    add("x", xs, WIDTH)
    add("k", ks, 4)
    add("m", ms, WIDTH)
    add("s", ss, 11)
    add("r", [m - s * s for m, s in zip(ms, ss)], 12)
    add("y", [math.isqrt((1 << 86) // m) for m in ms], 34)
    add("v", [math.isqrt((1 << 72) // x) for x in xs], 37)
    return table


def describe(value, names, matrix):
    """一個 qubit 的值 → 說明文字。"""
    if not value.any():
        return "0"
    if value.all():
        return "1"
    same = np.flatnonzero((matrix == value).all(axis=1))
    flip = np.flatnonzero((matrix == ~value).all(axis=1))
    labels = [names[i] for i in same[:2]] + ["~" + names[i] for i in flip[:2]]
    if labels:
        return "/".join(labels)
    agree = (matrix == value).mean(axis=1)
    best = int(np.argmax(np.maximum(agree, 1 - agree)))
    a = agree[best]
    return ("~" if a < 0.5 else "") + names[best] + f"({max(a, 1 - a):.2f})"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("circuit")
    parser.add_argument("points", help="指令編號（0 起算，逗號分隔）；在這條指令執行「之前」看")
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()

    circuit, body = read_body(args.circuit)
    xs = sample_x(args.shots, args.seed)
    table = known_bits(xs)
    names = list(table)
    matrix = np.array([table[n] for n in names])

    sim = km.Simulator(batch_size=len(xs), seed=args.seed + 1)
    bits = (xs[None, :] >> np.arange(WIDTH, dtype=np.uint64)[:, None]) & 1 == 1
    sim.write_across_shots(km.array([km.q(i) for i in range(WIDTH)]), bits)
    all_qubits = km.array([km.q(i) for i in range(circuit.num_qubits)])

    done = 0
    for point in sorted(int(p) for p in args.points.split(",")):
        sim.do(km.Circuit("\n".join(body[done:point])))
        done = point
        values = sim.read_across_shots(all_qubits)
        print(f"== 指令 {point} 之前")
        cells = [f"q{q}={describe(values[q], names, matrix)}" for q in range(circuit.num_qubits)]
        for i in range(0, len(cells), 6):
            print("   " + "  ".join(f"{c:18}" for c in cells[i:i + 6]))


if __name__ == "__main__":
    main()
