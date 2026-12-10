"""invsqrt 電路：正向與反算的逐輪比較、兩個指令點的狀態比較（issue #36）。

19ac00a3 的除法每一輪都是一次 Gidney 加減：正向算 carry、立刻 HMR 掉，相位修正延後到反算
（反算重算同一個 carry 時做 `Z q if b`）。所以「正向第 i 輪的 HMR 位元」在反算被用到的位置，
就標出反算的第 i 輪。這個工具用這個對應，把正向和反算一輪一輪對起來。

子指令：
  rounds A:B      正向指令 A..B 的 HMR 位元分輪（相鄰 < 20 條指令算同一輪），找出反算用到它們的位置，
                  印每輪正向／反算的 Toffoli（每 shot 平均）與累計差
  span A B        比較指令 A 與 B 之前的狀態：兩邊 qubit 的 affine span 維度、交集，
                  以及哪些 qubit 不在對方的 span 裡。--express 把 B 的 qubit 寫成 A 的 qubit
                  （加 --extra 的已知函數）的 XOR；--verify 對全部 x 窮舉確認這些式子

用法：
  .venv/bin/python tools/invsqrt_mirror_compare.py 電路.kmb rounds 2067:6300
  .venv/bin/python tools/invsqrt_mirror_compare.py 電路.kmb span 3922 29584
  .venv/bin/python tools/invsqrt_mirror_compare.py 電路.kmb span 3876 30128 --express 22,26 --verify

rounds 逐條指令跑 1024 shot 算 Toffoli（約 1 分鐘）；span 的窮舉每批 65536 個 x，記憶體 < 1 GiB。
"""

import argparse
import random
import re
import sys
from pathlib import Path

import kickmix as km
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from invsqrt_profile import MAX_X, cost_sample, live_sample, load_lines  # noqa: E402
from invsqrt_span_trace import AffineSpan, known_values, start_simulator, target_vectors  # noqa: E402


# ---------------------------------------------------------------- rounds


def toffoli_per_instruction(lines, shots, seed):
    """逐條指令的平均 Toffoli（均勻取樣的 x，和官方驗證同分布）。"""
    xs = cost_sample(shots, random.Random(seed))
    sim = start_simulator(xs, seed, counting=True)
    out = []
    prev = 0
    for line in lines:
        sim.do(km.Circuit(line))
        now = sim.operation_statistics().num_toffoli_like
        out.append((now - prev) / len(xs))
        prev = now
    return np.array(out)


def find_rounds(lines, start, stop):
    """正向 [start, stop) 的無條件 HMR 位元，分成一輪一輪；回傳 [[(指令, 位元), ...], ...]。"""
    rounds = []
    for i in range(start, stop):
        m = re.fullmatch(r"HMR q\d+ (b\d+)", lines[i])
        if not m:
            continue
        if rounds and i - rounds[-1][-1][0] < 20:
            rounds[-1].append((i, m.group(1)))
        else:
            rounds.append([(i, m.group(1))])
    return rounds


def cmd_rounds(lines, args):
    start, stop = (int(v) for v in args.target.split(":"))
    uses = {}  # 位元 → 反算第一次用到它的指令
    for i in range(args.rev_from, len(lines)):
        for bit in re.findall(r"if (b\d+)", lines[i]):
            uses.setdefault(bit, i)
    rounds = [[(i, b) for i, b in r if b in uses] for r in find_rounds(lines, start, stop)]
    rounds = [r for r in rounds if r]
    tof = toffoli_per_instruction(lines, args.cost_shots, args.seed)
    cum = np.concatenate([[0.0], np.cumsum(tof)])

    # 正向第 i 輪 = [第 i 輪第一個 HMR, 第 i+1 輪第一個 HMR)；
    # 反算第 i 輪 = [第 i 輪最早被用到處, 第 i-1 輪最早被用到處)（反算順序相反）
    firsts = [r[0][0] for r in rounds]
    rev = [min(uses[b] for _, b in r) for r in rounds]
    print(f"正向 {start}–{stop} 共 {len(rounds)} 輪；每 shot Toffoli（{args.cost_shots} shot 取樣）")
    print(f"{'輪（首位元）':<10} {'正向區間':>15} {'正向':>7} {'反算區間':>15} {'反算':>7} {'差':>7} {'累計差':>7}")
    total = 0.0
    for i, r in enumerate(rounds):
        f0, f1 = firsts[i], firsts[i + 1] if i + 1 < len(rounds) else stop
        # 反算區間截在 --rev-stop（之後是開根號的反算，不算進除法）
        r0 = min(rev[i], args.rev_stop)
        r1 = min(rev[i - 1], args.rev_stop) if i > 0 else args.rev_stop
        ft, rt = cum[f1] - cum[f0], cum[r1] - cum[r0]
        total += rt - ft
        print(f"{r[0][1]:<10} {f'{f0}–{f1 - 1}':>15} {ft:7.2f} {f'{r0}–{r1 - 1}':>15} {rt:7.2f} "
              f"{rt - ft:+7.2f} {total:+7.2f}")
    print(f"合計：正向 {cum[stop] - cum[firsts[0]]:.2f}，反算 {cum[args.rev_stop] - cum[rev[-1]]:.2f}")


# ---------------------------------------------------------------- span


def simulate_points(lines, num_qubits, xs, points, seed):
    """同一批 shot 依序跑到每個點，回傳 {點: (qubit, shot) 的 bool 陣列}。"""
    sim = start_simulator(xs, seed)
    all_qubits = km.array([km.q(i) for i in range(num_qubits)])
    out = {}
    prev = 0
    for p in sorted(points):
        sim.do(km.Circuit("\n".join(lines[prev:p])))
        prev = p
        out[p] = sim.read_across_shots(all_qubits)
    return out


def packed(bits):
    """bool 陣列（每列一個 qubit）→ 每列壓成一個整數（第 j 個 bit = 第 j 個 shot）。"""
    return [int.from_bytes(np.packbits(row, bitorder="little").tobytes(), "little") for row in bits]


def cmd_span(lines, num_qubits, args):
    a, b = int(args.a), int(args.b)
    xs = [x for x in live_sample(args.shots * 2, random.Random(args.seed)) if x >= args.xmin][:args.shots]
    mask = (1 << len(xs)) - 1
    states = simulate_points(lines, num_qubits, xs, {a, b}, args.seed + 1)
    va, vb = packed(states[a]), packed(states[b])
    extra_names = args.extra.split(",") if args.extra else []
    targets, _ = target_vectors(xs, extra_names, 0) if extra_names else ([], 0)

    span_a, span_b = AffineSpan(va, mask), AffineSpan(vb, mask)
    both = AffineSpan(va + vb, mask)
    print(f"取樣 {len(xs)} 個 x（x ≥ {args.xmin}）")
    print(f"dim({a}) = {span_a.rank()}，dim({b}) = {span_b.rank()}，dim(兩者合起來) = {both.rank()}，"
          f"交集 = {span_a.rank() + span_b.rank() - both.rank()}")
    for p, q, vp, sq in ((a, b, va, span_b), (b, a, vb, span_a)):
        miss = [f"q{i}" for i, v in enumerate(vp) if v not in (0, mask) and sq.express(v) is None]
        print(f"  {p} 的 qubit 不在 {q} 的 span：{' '.join(miss) or '（無）'}")
    known, _ = target_vectors(xs, ["k", "s", "c1"], 0)
    for p, vp in ((a, va), (b, vb)):
        sp = AffineSpan(vp, mask)
        have = [n for n, v in known if sp.express(v) is not None]
        print(f"  {p} 可由 XOR 取出：{' '.join(have) or '（無）'}")
    if not args.express:
        return 0

    # B 的指定 qubit 用 A 的 qubit（加 extra 已知函數）表示
    base = AffineSpan(va + [v for _, v in targets], mask)
    names = [f"q{i}@{a}" for i in range(num_qubits)] + [n for n, _ in targets]
    formulas = []
    for q in (int(v) for v in args.express.split(",")):
        e = base.express(vb[q])
        if e is None:
            print(f"  q{q}@{b}：不能用 {a} 的 qubit 表示")
            continue
        formulas.append((q, e[0], e[1]))
        print(f"  q{q}@{b} = {'~' if e[1] else ''}{'^'.join(names[i] for i in e[0]) or '0'}")
    if not args.verify or not formulas:
        return 0

    # 窮舉：全部 x，同一批 shot 跑到 A、再跑到 B，逐條式子比對
    wrong = {q: 0 for q, _, _ in formulas}
    xs_all = np.arange(args.xmin, MAX_X + 1, dtype=np.uint64)
    for begin in range(0, len(xs_all), args.batch):
        batch = xs_all[begin:begin + args.batch]
        st = simulate_points(lines, num_qubits, batch, {a, b}, args.seed + 2 + begin)
        values = [known_values(int(x)) for x in batch] if targets else []
        cols = []
        for label, _ in targets:
            name, bit = label[:-1].split("[")
            cols.append(np.array([(v[name] >> int(bit)) & 1 for v in values], dtype=bool))
        for q, combo, const in formulas:
            got = np.full(len(batch), bool(const))
            for i in combo:
                got ^= st[a][i] if i < num_qubits else cols[i - num_qubits]
            wrong[q] += int(np.count_nonzero(got != st[b][q]))
    bad = {q: n for q, n in wrong.items() if n}
    print(f"窮舉 x = {args.xmin}..{MAX_X}：" + ("全部相同" if not bad else f"有不同：{bad}"))
    return 0 if not bad else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("circuit")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("rounds", help="正向／反算逐輪 Toffoli")
    r.add_argument("target", help="正向指令範圍 A:B")
    r.add_argument("--rev-from", type=int, default=11620, help="反算從哪條指令開始找位元的使用")
    r.add_argument("--rev-stop", type=int, default=33136, help="反算第一輪（正向最早一輪）的結束指令")
    r.add_argument("--cost-shots", type=int, default=1024)
    r.add_argument("--seed", type=int, default=5)
    s = sub.add_parser("span", help="比較兩個指令點的狀態")
    s.add_argument("a", help="指令點 A（在這條指令之前）")
    s.add_argument("b", help="指令點 B")
    s.add_argument("--express", help="逗號分隔的 qubit 編號：把 B 的這些 qubit 用 A 的 qubit 表示")
    s.add_argument("--extra", help="表示時可多用的已知函數，例如 k（見 invsqrt_span_trace.py）")
    s.add_argument("--verify", action="store_true", help="對全部 x 窮舉確認 --express 的式子")
    s.add_argument("--shots", type=int, default=1000)
    s.add_argument("--seed", type=int, default=5)
    s.add_argument("--xmin", type=int, default=4, help="x < xmin 不列入（x = 1..3 的正規化有特例）")
    s.add_argument("--batch", type=int, default=65536)
    args = parser.parse_args()

    circuit, lines = load_lines(args.circuit)
    if args.command == "rounds":
        cmd_rounds(lines, args)
        return 0
    return cmd_span(lines, circuit.num_qubits, args)


if __name__ == "__main__":
    sys.exit(main())
