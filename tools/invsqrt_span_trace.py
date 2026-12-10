"""invsqrt 電路的 affine span 追蹤（issue #31）。

`invsqrt_qubit_roles.py` 只看「單一 qubit 等不等於某個 bit」。可是電路常把值存成幾個 qubit 的
XOR（例如非回復開根號的帶號餘數），單看一個 qubit 會以為那個值不存在。這個工具改問：
「這個 bit 能不能用目前所有 qubit 的 XOR（加常數）表示？」能的話，只用 CX／X 就能把它取出來，
所以它在這個時間點「存在」。

已知函數（m = x·4^k ∈ [2^20, 2^22)）：
  x、k、m        輸入與正規化
  s、r           s = isqrt(m)（11 bit），r = m − s²
  c1             非回復開根號留下的帶號餘數：s 是奇數時 = r，偶數時 = r − (2s+1)（14 bit 二補數）

子指令：
  trace  A:B     從指令 A 走到 B，每當「哪些 bit 存在」改變就印一行，附上從 A 起累計的 Toffoli
  verify I 名稱  在指令 I 之前，用取樣找出每個 bit 的 XOR 式子，再對全部 x 逐一檢查（窮舉）

用法：
  .venv/bin/python tools/invsqrt_span_trace.py 電路.kmb trace 876:2500
  .venv/bin/python tools/invsqrt_span_trace.py 電路.kmb verify 2067 s,c1

取樣預設 768 個 x（邊界值 + log 均勻 + 均勻）；verify 的窮舉每批 65536 個 x，記憶體 < 1 GiB。
"""

import argparse
import csv
import math
import random
import sys
from pathlib import Path

import kickmix as km
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from invsqrt_profile import MAX_X, WIDTH, cost_sample, live_sample, load_lines  # noqa: E402


# ---------------------------------------------------------------- 已知函數


def normalize(x):
    """回傳 (k, m)：m = x·4^k ∈ [2^20, 2^22)。"""
    k = 0
    while x * 4**k < 2**20:
        k += 1
    return k, x * 4**k


def known_values(x):
    """一個 x 的所有已知函數值（整數；c1 已轉成 14 bit 二補數）。"""
    k, m = normalize(x)
    s = math.isqrt(m)
    r = m - s * s
    c1 = r if s & 1 else r - (2 * s + 1)
    return {"x": x, "k": k, "m": m, "s": s, "r": r, "c1": c1 % (1 << 14)}


# 每個函數要看幾個 bit（s 的第 10 位永遠是 1，不看）
FUNC_BITS = {"x": WIDTH, "k": 4, "m": 22, "s": 10, "r": 12, "c1": 14}


# ---------------------------------------------------------------- GF(2) 消去


class AffineSpan:
    """一組 bit 向量（每個 bit 是一個 shot）的 affine span；可問某個向量能不能表示、怎麼表示。

    先讓每個向量在第 0 個 shot 變成 0（必要時整個反相、記下常數），常數就消掉了。
    """

    def __init__(self, vectors, mask):
        self.mask = mask
        self.rows = {}  # 最高位 → (向量, 用到的 qubit 集合, 常數)
        for q, v in enumerate(vectors):
            self._insert(v, {q})

    def _reduce(self, v, combo):
        const = v & 1
        if const:
            v ^= self.mask
        while v:
            top = v.bit_length() - 1
            if top not in self.rows:
                break
            rv, rc, rk = self.rows[top]
            v ^= rv
            combo = combo ^ rc
            const ^= rk
        return v, combo, const

    def _insert(self, v, combo):
        v, combo, const = self._reduce(v, combo)
        if v:
            self.rows[v.bit_length() - 1] = (v, combo, const)

    def rank(self):
        return len(self.rows)

    def express(self, v):
        """v = XOR(qubits) ⊕ 常數 的話回傳 (qubit 清單, 常數)，否則 None。"""
        rest, combo, const = self._reduce(v, set())
        if rest:
            return None
        return sorted(combo), const


def bit_vector(values, bit):
    """每個 shot 的第 bit 位，壓成一個整數（第 j 個 bit = 第 j 個 shot）。"""
    out = 0
    for j, v in enumerate(values):
        out |= ((v >> bit) & 1) << j
    return out


# ---------------------------------------------------------------- 模擬


def x_bits(xs):
    values = np.asarray(xs, dtype=np.uint64)
    return (values[None, :] >> np.arange(WIDTH, dtype=np.uint64)[:, None]) & 1 == 1


def start_simulator(xs, seed, counting=False):
    sim = km.Simulator(batch_size=len(xs), counting_operations=counting, debug_print=False, seed=seed)
    sim.write_across_shots(km.array([km.q(i) for i in range(WIDTH)]), x_bits(xs))
    return sim


def sample_states(lines, num_qubits, stop, keep_from, args):
    """取樣模擬到 stop，回傳 {指令編號: 每個 qubit 的 bit 向量} 與逐指令的平均 Toffoli。"""
    rng = random.Random(args.seed)
    xs = live_sample(args.shots, rng)
    cost_xs = cost_sample(args.cost_shots, rng)
    sim = start_simulator(xs, args.seed + 1)
    cost_sim = start_simulator(cost_xs, args.seed + 2, counting=True)
    all_qubits = km.array([km.q(i) for i in range(num_qubits)])
    states = {}
    toffoli = []
    prev = 0
    for index in range(stop + 1):
        if index >= keep_from:
            states[index] = sim.read_across_shots(all_qubits, out=int)
        if index == stop:
            break
        one = km.Circuit(lines[index])
        sim.do(one)
        cost_sim.do(one)
        now = cost_sim.operation_statistics().num_toffoli_like
        toffoli.append((now - prev) / len(cost_xs))
        prev = now
    return xs, states, toffoli


def target_vectors(xs, names, xmin):
    """(名稱[bit], 向量)；只留 x ≥ xmin 的 shot 用的遮罩另外回傳。"""
    values = [known_values(x) for x in xs]
    out = []
    for name in names:
        column = [v[name] for v in values]
        for bit in range(FUNC_BITS[name]):
            out.append((f"{name}[{bit}]", bit_vector(column, bit)))
    keep = bit_vector([1 if x >= xmin else 0 for x in xs], 0)
    return out, keep


def project(vectors, keep):
    """只留 keep 為 1 的 shot（把它們壓到低位），讓排除的小 x 不影響判斷。"""
    positions = [j for j in range(keep.bit_length()) if (keep >> j) & 1]

    def one(v):
        out = 0
        for i, j in enumerate(positions):
            out |= ((v >> j) & 1) << i
        return out

    return [one(v) for v in vectors], (1 << len(positions)) - 1


# ---------------------------------------------------------------- trace


def cmd_trace(lines, num_qubits, args):
    start, stop = (int(v) for v in args.target.split(":"))
    xs, states, toffoli = sample_states(lines, num_qubits, stop, start, args)
    names = args.funcs.split(",")
    targets, keep = target_vectors(xs, names, args.xmin)
    tvecs, mask = project([v for _, v in targets], keep)
    print(f"指令 {start}–{stop}，取樣 {len(xs)} 個 x（判斷只用 x ≥ {args.xmin}）；"
          f"每列：指令、從 {start} 起累計 Toffoli、rank、各函數哪些 bit 存在（1 = 可由 XOR 表示）")
    prev = None
    for index in range(start, stop + 1):
        qubits, _ = project(states[index], keep)
        span = AffineSpan(qubits, mask)
        row = []
        offset = 0
        for name in names:
            n = FUNC_BITS[name]
            bits = "".join("1" if span.express(v) is not None else "." for v in tvecs[offset:offset + n])
            row.append(f"{name}:{bits}")
            offset += n
        if row != prev:
            spent = sum(toffoli[start:index])
            print(f"  {index:>6}  {spent:7.2f}  rank {span.rank():2}  " + " ".join(row))
            prev = row
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["index", "toffoli_per_shot"])
            for i, t in enumerate(toffoli):
                w.writerow([i, f"{t:.6f}"])


# ---------------------------------------------------------------- verify


def cmd_verify(lines, num_qubits, args):
    point = int(args.target)
    names = args.funcs.split(",")
    xs, states, _ = sample_states(lines, num_qubits, point, point, args)
    targets, keep = target_vectors(xs, names, args.xmin)
    qubits, mask = project(states[point], keep)
    span = AffineSpan(qubits, mask)
    formulas = []
    for (label, _), v in zip(targets, project([v for _, v in targets], keep)[0]):
        e = span.express(v)
        if e is None:
            print(f"  {label}：取樣中就不能用 XOR 表示，略過")
            continue
        formulas.append((label, e[0], e[1]))
        expr = "^".join(f"q{q}" for q in e[0]) or "0"
        print(f"  {label} = {'~' if e[1] else ''}{expr}")

    # 窮舉：全部 x，跑到 point，逐 bit 比對
    prefix = km.Circuit("\n".join(lines[:point]))
    all_qubits = km.array([km.q(i) for i in range(num_qubits)])
    bad = {label: [0, []] for label, _, _ in formulas}  # 名稱 → [不同的 x 數, 前幾個例子]
    xs_all = np.arange(1, MAX_X + 1, dtype=np.uint64)
    for begin in range(0, MAX_X, args.batch):
        batch = xs_all[begin:begin + args.batch]
        sim = start_simulator(batch, args.seed + begin)
        sim.do(prefix)
        q = sim.read_across_shots(all_qubits)  # (qubit, shot) 的 bool 陣列
        values = [known_values(int(x)) for x in batch]
        for label, combo, const in formulas:
            name, bit = label[:-1].split("[")
            want = np.array([(v[name] >> int(bit)) & 1 for v in values], dtype=bool)
            got = np.zeros(len(batch), dtype=bool) ^ bool(const)
            for c in combo:
                got ^= q[c]
            wrong = np.flatnonzero((got != want) & (batch >= args.xmin))
            bad[label][0] += len(wrong)
            bad[label][1] = (bad[label][1] + [int(batch[i]) for i in wrong[:3]])[:3]
    total = sum(n for n, _ in bad.values())
    print(f"窮舉 x = {args.xmin}..{MAX_X}：{len(formulas)} 個 bit，" + ("全部相同" if total == 0 else "有不同："))
    for label, (n, examples) in bad.items():
        if n:
            print(f"  {label}：{n} 個 x 不同，例如 {examples}")
    return 0 if total == 0 else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("circuit")
    parser.add_argument("command", choices=["trace", "verify"])
    parser.add_argument("target", help="trace：A:B；verify：指令編號（在這條指令執行之前看）")
    parser.add_argument("funcs", nargs="?", default="s,c1,r,m", help="逗號分隔：x,k,m,s,r,c1")
    parser.add_argument("--shots", type=int, default=768)
    parser.add_argument("--cost-shots", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--xmin", type=int, default=4, help="x < xmin 不列入判斷（x = 1..3 的正規化有特例）")
    parser.add_argument("--batch", type=int, default=65536)
    parser.add_argument("--csv", help="trace 時把逐指令 Toffoli 寫成 CSV")
    args = parser.parse_args()

    circuit, lines = load_lines(args.circuit)
    if args.command == "trace":
        cmd_trace(lines, circuit.num_qubits, args)
        return 0
    return cmd_verify(lines, circuit.num_qubits, args)


if __name__ == "__main__":
    sys.exit(main())
