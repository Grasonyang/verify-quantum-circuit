"""invsqrt 電路剖面工具（issue #15）。

對一份 invsqrt 電路（.kmb 或 .kmx）做取樣模擬，一次跑一條指令，印出：
  1. 逐指令的 live-qubit 數，以及「所有 qubit 都被佔用」的區段
  2. 切成階段後，各階段的平均 Toffoli 數
  3. 每個 Z_POW 的角度、權重位元、平均每 shot 執行幾次

「佔用」有三種算法（都是用取樣的 x 估計，不是證明）：
  - scratch 非零：x 以外的 qubit 在某個 shot 不是 0。這是「14 個 scratch 被佔滿」
    的傳統說法，但這個電路會把 x 的 qubit 也拿來當暫存，所以只看 scratch 不夠。
  - 非常數：qubit 在取樣的 shot 之間值不一樣（x 與 scratch 都算）。值固定是 0 或 1
    的 qubit 沒有帶資訊（固定是 1 就補一個 X），可以拿去重用。
  - affine rank：把每個 qubit 在各 shot 的值當成 GF(2) 向量，算它們的秩（常數不算）。
    某個 qubit 若等於其他 qubit 的 XOR，只用 CX 就能清成 0，不花 Toffoli。
    所以 rank 是「不花 Toffoli 就騰不出來」的 qubit 數。

用法：
  .venv/bin/python tools/invsqrt_profile.py 電路.kmb
  .venv/bin/python tools/invsqrt_profile.py 電路.kmb --csv out/profile/invsqrt.csv
  .venv/bin/python tools/invsqrt_profile.py 電路.kmb --cuts 876,5631,10577,11620,13493,21115,24540,32807

記憶體：官方範例（260 qubit）實測約 160 MB；公開最佳（36 qubit）約 25 秒跑完。
"""

import argparse
import csv
import io
import math
import random
import sys
from fractions import Fraction
from pathlib import Path

import kickmix as km
import numpy as np

# 題目參數（官方驗證程式的預設值：n_p = 10）
N_P = 10
WIDTH = 2 * N_P + 2  # x 有 22 個 qubit
MAX_X = 3 * (2**N_P - 2) ** 2  # 3,133,452
PRECISION_BITS = 24  # 容許誤差 tol(x) = 2^-24 / sqrt(x) 圈


# ---------------------------------------------------------------- 讀電路


def load_lines(path):
    """讀電路，回傳 (指令文字的 list, 註冊資料)。

    kickmix 的 Circuit 不能一條一條取出指令，所以先轉成 kmx 文字再逐行讀。
    REGISTER / APPEND_TO_REGISTER 只是宣告，不算指令。
    """
    circuit = km.Circuit.from_file(str(path))
    text = io.StringIO()
    circuit.to_file(text, format="kmx")
    lines = []
    for line in text.getvalue().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("REGISTER") or line.startswith("APPEND_TO_REGISTER"):
            continue
        lines.append(line)
    return circuit, lines


def split_condition(line):
    """把 "CCX q1 q2 q3 if b7" 拆成 ("CCX", ["q1","q2","q3"], "b7")。"""
    cond = None
    if " if " in line:
        line, cond = line.rsplit(" if ", 1)
    parts = line.split()
    return parts[0], parts[1:], cond


# ---------------------------------------------------------------- 取樣


def live_sample(n, rng):
    """看佔用用的 x：邊界值 + 2 的次方附近 + log 均勻 + 均勻。"""
    xs = [1, 2, 3, 4, 5, 484, MAX_X, MAX_X - 1]
    for k in range(1, WIDTH):
        for x in (2**k - 1, 2**k, 2**k + 1):
            if 1 <= x <= MAX_X:
                xs.append(x)
    while len(xs) < n * 2 // 3:
        xs.append(int(2 ** rng.uniform(0, math.log2(MAX_X))))
    while len(xs) < n:
        xs.append(rng.randint(1, MAX_X))
    return xs[:n]


def cost_sample(n, rng):
    """算平均 Toffoli 用的 x：在 [1, MAX_X] 均勻取，和官方驗證的分布一樣。"""
    return [rng.randint(1, MAX_X) for _ in range(n)]


def make_simulator(xs, x_qubits, seed):
    sim = km.Simulator(batch_size=len(xs), counting_operations=True,
                       debug_print=False, seed=seed)
    values = np.array(xs, dtype=np.uint64)
    bits = (values[None, :] >> np.arange(WIDTH, dtype=np.uint64)[:, None]) & 1 == 1
    sim.write_across_shots(x_qubits, bits)
    return sim


# ---------------------------------------------------------------- 佔用的計算


def affine_rank(vectors, mask):
    """一組 bit-packed 向量（每個 bit 是一個 shot）在 GF(2) 上、扣掉常數後的秩。

    先讓每個向量在第 0 個 shot 的值變成 0（必要時整個反相），
    常數向量就變成 0，「XOR 加常數」的關係就變成一般的線性關係。
    """
    basis = {}  # 最低位的 1 在哪 → 向量
    for v in vectors:
        if v & 1:
            v ^= mask
        while v:
            low = v & -v
            if low in basis:
                v ^= basis[low]
            else:
                basis[low] = v
                break
    return len(basis)


def simulate(lines, num_qubits, x_ids, args):
    """一條一條模擬，回傳每條指令跑完後的統計（dict 的 list）。"""
    rng = random.Random(args.seed)
    x_qubits = km.array([km.q(i) for i in x_ids])
    all_qubits = km.array([km.q(i) for i in range(num_qubits)])
    scratch_ids = [i for i in range(num_qubits) if i not in set(x_ids)]

    live_xs = live_sample(args.live_shots, rng)
    cost_xs = cost_sample(args.cost_shots, rng)
    live_sim = make_simulator(live_xs, x_qubits, args.seed + 1)
    cost_sim = make_simulator(cost_xs, x_qubits, args.seed + 2)
    live_mask = (1 << len(live_xs)) - 1

    rows = []
    prev_tof = 0
    prev_rot = 0
    for index, line in enumerate(lines):
        one = km.Circuit(line)
        live_sim.do(one)
        cost_sim.do(one)

        # 每個 qubit 在各 shot 的值，壓成一個整數（第 k 個 bit = 第 k 個 shot）
        values = live_sim.read_across_shots(all_qubits, out=int)
        varying = [v != 0 and v != live_mask for v in values]
        nonzero = [v != 0 for v in values]

        stats = cost_sim.operation_statistics()
        tof = stats.num_toffoli_like
        rot = stats.num_z_pow(min_clifford_hierarchy_level=4)
        rows.append({
            "index": index,
            "instruction": line,
            "varying": sum(varying),
            "rank": affine_rank(values, live_mask),
            "scratch_nonzero": sum(nonzero[i] for i in scratch_ids),
            "varying_qubits": [i for i in range(num_qubits) if varying[i]],
            "toffoli": (tof - prev_tof) / len(cost_xs),
            "rotation": (rot - prev_rot) / len(cost_xs),
        })
        prev_tof, prev_rot = tof, rot

    check = check_outputs(live_sim, live_xs, x_qubits, scratch_ids, args.beta)
    check_cost = check_outputs(cost_sim, cost_xs, x_qubits, scratch_ids, args.beta)
    return rows, check, check_cost


def check_outputs(sim, xs, x_qubits, scratch_ids, beta):
    """跑完後檢查：x 還原、scratch 歸零、相位誤差 / 容許值的最大比例。"""
    values = np.array(xs, dtype=np.uint64)
    bits = sim.read_across_shots(x_qubits)
    got = (bits.astype(np.uint64) << np.arange(WIDTH, dtype=np.uint64)[:, None]).sum(axis=0)
    x_ok = bool(np.array_equal(got, values))
    scratch = km.array([km.q(i) for i in scratch_ids])
    scratch_ok = not bool(sim.read_across_shots(scratch).any())
    worst = 0.0
    for i, x in enumerate(xs):
        turns = Fraction(sim.read_shot_phase(i)) / 2  # 模擬器給的是半圈
        target = beta / math.sqrt(x)
        error = float(turns % 1) - target % 1
        error = (error + 0.5) % 1 - 0.5
        tol = 2.0**-PRECISION_BITS * beta / math.sqrt(x)
        worst = max(worst, abs(error) / tol)
    return {"x_restored": x_ok, "scratch_clean": scratch_ok, "worst_error_over_tol": worst}


# ---------------------------------------------------------------- 區段與階段


def runs_where(rows, test):
    """找出連續滿足 test(row) 的區段，回傳 [(開始, 結束後一格), ...]。"""
    segments = []
    start = None
    for row in rows:
        if test(row):
            if start is None:
                start = row["index"]
        elif start is not None:
            segments.append((start, row["index"]))
            start = None
    if start is not None:
        segments.append((start, len(rows)))
    return segments


def auto_cuts(rows, lines, min_len):
    """沒給 --cuts 時，自己找階段的切點。

    1. 電路有 INFO_TAG "@enter:名稱" 就用它（只看最外層）。
    2. 否則：第一個 / 最後一個非 Clifford 的 Z_POW 前後各切一刀（相位階段），
       其餘部分在「scratch 非零數」的低谷切，每段至少 min_len 條指令。
    """
    cuts = []
    depth = 0
    for i, line in enumerate(lines):
        if line.startswith("INFO_TAG"):
            if '"@enter:' in line:
                if depth == 0:
                    cuts.append(i)
                depth += 1
            elif '"@exit:' in line:
                depth -= 1
                if depth == 0:
                    cuts.append(i + 1)
    if cuts:
        return sorted(set(c for c in cuts if 0 < c < len(lines)))

    rot_index = [r["index"] for r in rows if is_rotation_line(r["instruction"])]
    fixed = []
    if rot_index:
        fixed = [rot_index[0], rot_index[-1] + 1]

    # 低谷：scratch 非零數是前後 min_len 條指令內的最小值，而且比該範圍的最大值小 3 以上
    level = [r["scratch_nonzero"] for r in rows]
    valleys = []
    i = 0
    while i < len(rows):
        lo = max(0, i - min_len)
        hi = min(len(rows), i + min_len)
        window = level[lo:hi]
        if level[i] == min(window) and max(window) - level[i] >= 3:
            # 低谷可能平平的一長段，取它的中間
            j = i
            while j + 1 < len(rows) and level[j + 1] == level[i]:
                j += 1
            valleys.append((i + j) // 2)
            i = j + 1
        else:
            i += 1

    cuts = list(fixed)
    for v in valleys:
        if all(abs(v - c) >= min_len for c in cuts):
            cuts.append(v)
    return sorted(c for c in cuts if 0 < c < len(rows))


def stage_table(rows, cuts, full):
    """每個階段的統計；full 是 qubit 總數，用來數「rank 滿載」的指令。"""
    bounds = [0] + list(cuts) + [len(rows)]
    table = []
    for a, b in zip(bounds, bounds[1:]):
        part = rows[a:b]
        ops = {}
        for r in part:
            name = split_condition(r["instruction"])[0]
            ops[name] = ops.get(name, 0) + 1
        table.append({
            "start": a,
            "stop": b,
            "toffoli": sum(r["toffoli"] for r in part),
            "rotation": sum(r["rotation"] for r in part),
            "max_rank": max(r["rank"] for r in part),
            "full_rank": sum(1 for r in part if r["rank"] >= full),
            # 滿載區段從這個階段開始的有幾段（前一條指令還沒滿載）
            "full_segments": sum(1 for r in part if r["rank"] >= full
                                 and (r["index"] == 0 or rows[r["index"] - 1]["rank"] < full)),
            "max_scratch": max(r["scratch_nonzero"] for r in part),
            "hmr": ops.get("HMR", 0) + ops.get("R", 0),
            "ccx": ops.get("CCX", 0) + ops.get("CCZ", 0) + ops.get("CSWAP", 0),
        })
    return table


# ---------------------------------------------------------------- rotation


def z_pow_angle(line):
    """Z_POW 的角度（單位：半圈），用 Fraction 保留全部位數。"""
    name, args, _ = split_condition(line)
    return Fraction(args[1])


def angle_class(half_turns):
    """和官方驗證程式同樣的分類：clifford / t / rotation。"""
    if half_turns % Fraction(1, 2) == 0:
        return "clifford"
    if half_turns % Fraction(1, 4) == 0:
        return "t"
    return "rotation"


def is_rotation_line(line):
    return line.startswith("Z_POW") and angle_class(z_pow_angle(line)) == "rotation"


def rotation_rows(rows):
    """每個 Z_POW 一列：qubit、角度、權重 2^-m 圈、和 2^-m 差多少、每 shot 平均次數。"""
    out = []
    for r in rows:
        line = r["instruction"]
        if not line.startswith("Z_POW"):
            continue
        name, args, cond = split_condition(line)
        half = z_pow_angle(line) % 2
        if half > 1:
            half -= 2  # 換到 (-1, 1] 半圈
        turns = half / 2
        kind = angle_class(half)
        if turns == 0:
            m, rel = None, None
        else:
            m = round(-math.log2(abs(float(turns))))
            rel = abs(float(turns)) * 2**m - 1  # 和最近的 2^-m 差幾成
        out.append({
            "index": r["index"],
            "qubit": args[0],
            "cond": cond,
            "kind": kind,
            "turns": float(turns),
            "weight_bit": m,
            "rel_offset": rel,
            "per_shot": r["rotation"] if kind == "rotation" else None,
        })
    return out


# ---------------------------------------------------------------- 輸出


def print_report(circuit, lines, rows, cuts, check, check_cost, args):
    num_qubits = circuit.num_qubits
    print(f"電路：{args.circuit}")
    print(f"  qubit {num_qubits}（x {WIDTH} + scratch {num_qubits - WIDTH}），指令 {len(lines)} 條")
    print(f"  取樣：看佔用 {args.live_shots} shot，算成本 {args.cost_shots} shot（x 均勻），seed {args.seed}")
    for label, c in (("看佔用的取樣", check), ("算成本的取樣", check_cost)):
        print(f"  檢查（{label}）：x 還原 {c['x_restored']}，scratch 歸零 {c['scratch_clean']}，"
              f"最大 誤差/容許 = {c['worst_error_over_tol']:.4f}")
    total_tof = sum(r["toffoli"] for r in rows)
    total_rot = sum(r["rotation"] for r in rows)
    print(f"  平均每 shot：Toffoli {total_tof:.2f}，rotation {total_rot:.2f}")

    # 1. 佔用
    print()
    print("== 1. live-qubit 剖面 ==")
    for key, label in (("scratch_nonzero", "scratch 非零"),
                       ("varying", f"非常數（{num_qubits} 個都算）"),
                       ("rank", "affine rank")):
        values = [r[key] for r in rows]
        top = max(values)
        print(f"  {label:20} 最大 {top:3}，達到最大的指令 {values.count(top):6} 條")

    print("  affine rank 的分布（rank: 指令條數）：", end="")
    ranks = [r["rank"] for r in rows]
    top = max(ranks)
    for value in range(top, top - 4, -1):
        print(f"  {value}: {ranks.count(value)}", end="")
    print(f"  更小: {sum(1 for v in ranks if v <= top - 4)}")

    full = num_qubits
    print()
    print(f"  rank = {full}（{full} 個 qubit 全都帶著 XOR 也消不掉的資訊）的區段：")
    print_segments(rows, runs_where(rows, lambda r: r["rank"] >= full), args.top)
    print()
    print(f"  非常數 = {full}（rank 可能較小）的區段：")
    print_segments(rows, runs_where(rows, lambda r: r["varying"] >= full), args.top)
    print()
    scratch_full = num_qubits - WIDTH
    print(f"  scratch 非零 = {scratch_full} 的區段：")
    print_segments(rows, runs_where(rows, lambda r: r["scratch_nonzero"] >= scratch_full), args.top)

    # 2. 階段
    print()
    print("== 2. 階段（指令編號從 0 起算；--cuts 可自訂切點）==")
    print(f"  切點：{','.join(str(c) for c in cuts)}")
    print(f"  {'範圍':>15} {'指令':>6} {'Toffoli':>9} {'佔比':>6} {'rot':>5} "
          f"{'CCX類':>5} {'HMR':>5} {'最大rank':>8} {'滿載段數':>6} {'滿載條數':>6} {'最大scratch':>6}")
    for s in stage_table(rows, cuts, num_qubits):
        share = s["toffoli"] / total_tof if total_tof else 0
        print(f"  {s['start']:>7}-{s['stop'] - 1:<7} {s['stop'] - s['start']:>6} {s['toffoli']:>9.2f} "
              f"{share:>6.1%} {s['rotation']:>5.1f} {s['ccx']:>5} {s['hmr']:>5} "
              f"{s['max_rank']:>8} {s['full_segments']:>8} {s['full_rank']:>8} {s['max_scratch']:>11}")

    # 3. rotation
    print()
    print("== 3. Z_POW 清單（相位 = 角度/2 圈；權重 m 表示 ≈ ±2^-m 圈）==")
    print(f"  {'指令':>6} {'qubit':>5} {'種類':>8} {'相位(圈)':>14} {'m':>3} {'偏離2^-m':>10} "
          f"{'每shot次數':>8} 條件")
    for z in rotation_rows(rows):
        m = "" if z["weight_bit"] is None else str(z["weight_bit"])
        rel = "" if z["rel_offset"] is None else f"{z['rel_offset']:+.2e}"
        per = "" if z["per_shot"] is None else f"{z['per_shot']:.3f}"
        print(f"  {z['index']:>6} {z['qubit']:>5} {z['kind']:>8} {z['turns']:>+14.6e} {m:>3} "
              f"{rel:>10} {per:>8} {z['cond'] or ''}")


def print_segments(rows, segments, top):
    if not segments:
        print("    （沒有）")
        return
    total = sum(b - a for a, b in segments)
    print(f"    共 {len(segments)} 段、{total} 條指令；最長的 {min(top, len(segments))} 段：")
    longest = sorted(segments, key=lambda s: -(s[1] - s[0]))[:top]
    for a, b in sorted(longest):
        tof = sum(r["toffoli"] for r in rows[a:b])
        print(f"    指令 {a:>6}-{b - 1:<6} 長 {b - a:>5}  Toffoli {tof:7.2f}  "
              f"開頭：{rows[a]['instruction'][:40]}")


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "instruction", "scratch_nonzero", "varying", "rank",
                    "toffoli_per_shot", "rotation_per_shot", "varying_qubits"])
        for r in rows:
            w.writerow([r["index"], r["instruction"][:80], r["scratch_nonzero"], r["varying"],
                        r["rank"], f"{r['toffoli']:.6f}", f"{r['rotation']:.6f}",
                        " ".join(str(q) for q in r["varying_qubits"])])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("circuit", help="invsqrt 電路（.kmb 或 .kmx）")
    parser.add_argument("--live-shots", type=int, default=512, help="看佔用的取樣數（預設 512）")
    parser.add_argument("--cost-shots", type=int, default=1024, help="算 Toffoli 的取樣數（預設 1024）")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--cuts", default="", help="自訂階段切點，例如 2100,9099")
    parser.add_argument("--min-stage", type=int, default=1500, help="自動切階段時每段最少幾條指令")
    parser.add_argument("--top", type=int, default=12, help="每種區段最多列幾段")
    parser.add_argument("--csv", help="把逐指令的結果寫成 CSV")
    args = parser.parse_args()

    circuit, lines = load_lines(args.circuit)
    registers = circuit.register_data
    if list(registers) != ["x"] or len(registers["x"]) != WIDTH:
        sys.exit(f"不是 invsqrt 的電路：registers = {list(registers)}")
    x_ids = [q.id for q in registers["x"]]

    rows, check, check_cost = simulate(lines, circuit.num_qubits, x_ids, args)
    if args.cuts:
        cuts = [int(c) for c in args.cuts.split(",")]
    else:
        cuts = auto_cuts(rows, lines, args.min_stage)
    print_report(circuit, lines, rows, cuts, check, check_cost, args)
    if args.csv:
        write_csv(args.csv, rows)
        print(f"\n逐指令結果寫到 {args.csv}")


if __name__ == "__main__":
    main()
