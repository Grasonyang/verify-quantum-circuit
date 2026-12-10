"""invsqrt 的 rotation 角度重調（issue #16）。

電路的相位 = 固定部分（Clifford／T，跟角度無關）+ Σ_j 角度_j × s_j(x)，
s_j(x) 是第 j 個 rotation 作用時那個 qubit 的值（0 或 1）。
所以只要把每個 x 的 s_j(x) 記下來，就能不重跑電路，直接算「換一組角度後的誤差」。

官方驗證程式的 rotation 成本看的是「最小餘裕」：
    min_margin = min over x of (tol(x) - |error(x)|)      （絕對值，不是比例）
    eps = pi * min_margin / n_rot，每個 rotation 花 0.56 log2(1/eps) + 5.3 個 T
所以餘裕變成 2 倍，每個 rotation 省 0.56 T。這個工具用線性規劃找讓最小餘裕最大的角度。

用法：
  # 1. 對全部 x 模擬一次，存下 s_j(x)（約 1 分鐘，記憶體 < 1 GB）
  .venv/bin/python tools/invsqrt_angle_fit.py collect 電路.kmb out/angle/bits.npz
  # 2. 看目前角度的誤差分布
  .venv/bin/python tools/invsqrt_angle_fit.py report 電路.kmb out/angle/bits.npz
  # 3. 解 LP，寫出新角度的電路
  .venv/bin/python tools/invsqrt_angle_fit.py fit 電路.kmb out/angle/bits.npz 新電路.kmb

假設：每個 rotation 都不在條件區塊裡、每個 shot 剛好執行一次（19ac00a3 是這樣，collect 會檢查）。
"""

import argparse
import io
import math
import sys
import time
from fractions import Fraction

import kickmix as km
import numpy as np

N_P = 10
WIDTH = 2 * N_P + 2
MAX_X = 3 * (2**N_P - 2) ** 2
PRECISION_BITS = 24
MASK64 = (1 << 64) - 1


# ---------------------------------------------------------------- 讀寫電路


def read_kmx_lines(path):
    """讀電路，轉成 kmx 文字的行（含 REGISTER 宣告）。"""
    circuit = km.Circuit.from_file(str(path))
    text = io.StringIO()
    circuit.to_file(text, format="kmx")
    return [line for line in text.getvalue().splitlines() if line.strip()]


def is_declaration(line):
    return line.startswith("REGISTER") or line.startswith("APPEND_TO_REGISTER")


def is_rotation(line):
    """非 Clifford、非 T 的 Z_POW（官方驗證程式算成 rotation 的那種）。"""
    if not line.startswith("Z_POW"):
        return False
    angle = Fraction(line.split()[2])
    return angle % Fraction(1, 4) != 0


def rotation_positions(lines):
    """rotation 在 lines 裡的位置；順便檢查沒有條件、不在 PUSH_CONDITION 區塊裡。"""
    depth = 0
    found = []
    for i, line in enumerate(lines):
        if line.startswith("PUSH_CONDITION"):
            depth += 1
        elif line.startswith("POP_CONDITION"):
            depth -= 1
        elif is_rotation(line):
            if depth or " if " in line:
                raise ValueError(f"第 {i} 行的 rotation 有條件，這個工具不支援：{line[:60]}")
            found.append(i)
    return found


def angle_of(line):
    """Z_POW 的角度，半圈。"""
    return Fraction(line.split()[2])


def qubit_of(line):
    return int(line.split()[1][1:])


# ---------------------------------------------------------------- 參考值（和官方驗證程式一樣的算法）


def reference(xs):
    """每個 x 的 target 與 tol，單位 2^-64 圈（uint64）。"""
    rs = [math.isqrt((1 << 130) // x) for x in xs.tolist()]
    target = np.array([((r + 1) >> 1) & MASK64 for r in rs], dtype=np.uint64)
    tol = np.array([min(r >> (PRECISION_BITS + 1), 1 << 63) for r in rs], dtype=np.uint64)
    return target, tol


def half_turns_to_units(half_turns):
    n, d = Fraction(half_turns).as_integer_ratio()
    return (((n << 64) // d + 1) >> 1) & MASK64


# ---------------------------------------------------------------- collect


def collect(args):
    lines = read_kmx_lines(args.circuit)
    body = [line for line in lines if not is_declaration(line)]
    rot = rotation_positions(body)
    print(f"指令 {len(body)} 條，rotation {len(rot)} 個")

    # 在每個 rotation 前切開；rotation 本身拿掉，改成讀那個 qubit 的值
    pieces = []
    start = 0
    for i in rot:
        pieces.append(km.Circuit("\n".join(body[start:i])))
        start = i + 1
    pieces.append(km.Circuit("\n".join(body[start:])))
    rot_qubits = [km.array([km.q(qubit_of(body[i]))]) for i in rot]

    x_qubits = km.array([km.q(i) for i in range(WIDTH)])
    batch = args.batch
    xs_all = np.arange(1, MAX_X + 1, dtype=np.uint64)
    bits = np.zeros((len(rot), MAX_X), dtype=bool)
    base = np.zeros(MAX_X, dtype=np.uint8)  # 固定部分的相位，單位 1/4 半圈（= 1/8 圈）
    t0 = time.time()
    for start in range(0, MAX_X, batch):
        xs = xs_all[start:start + batch]
        n = len(xs)
        sim = km.Simulator(batch_size=n, seed=args.seed + start)
        sim.write_across_shots(x_qubits, (xs[None, :] >> np.arange(WIDTH, dtype=np.uint64)[:, None]) & 1 == 1)
        for j, piece in enumerate(pieces):
            sim.do(piece)
            if j < len(rot):
                bits[j, start:start + n] = sim.read_across_shots(rot_qubits[j])[0]
        for i in range(n):
            phase = Fraction(sim.read_shot_phase(i)) % 2
            quarter = phase * 4
            if quarter.denominator != 1:
                raise ValueError(f"x={xs[i]} 的固定相位不是 1/4 半圈的倍數：{phase}")
            base[start + i] = int(quarter)
        if start // batch % 8 == 0:
            print(f"  {start + n:>8} / {MAX_X}  {time.time() - t0:.0f} 秒", flush=True)
    angles = np.array([str(angle_of(body[i])) for i in rot])
    np.savez_compressed(args.bits, bits=np.packbits(bits, axis=1), base=base, angles=angles,
                        positions=np.array(rot))
    print(f"存到 {args.bits}")


def load_bits(path):
    data = np.load(path)
    n = MAX_X
    bits = np.unpackbits(data["bits"], axis=1, count=n).astype(bool)
    return bits, data["base"], [Fraction(a) for a in data["angles"]], data["positions"]


# ---------------------------------------------------------------- 誤差


def phase_units(bits, base, angles):
    """每個 x 的總相位，單位 2^-64 圈（uint64，自然 mod 1 圈）。"""
    total = base.astype(np.uint64) << np.uint64(61)  # 1/4 半圈 = 1/8 圈 = 2^61 單位
    for j, a in enumerate(angles):
        total = total + np.where(bits[j], np.uint64(half_turns_to_units(a)), np.uint64(0))
    return total


def errors(bits, base, angles, target):
    """誤差（int64，單位 2^-64 圈，落在 [-1/2, 1/2) 圈）。"""
    return (phase_units(bits, base, angles) - target).view(np.int64)


def summarize(err, tol, label):
    used = np.abs(err).astype(np.float64)
    tolf = tol.astype(np.float64)
    margin = tolf - used
    ratio = used / tolf
    worst = int(np.argmin(margin))
    print(f"[{label}] 最小餘裕 {margin.min() / 2**64:.4e} 圈（x = {worst + 1}），"
          f"最大 誤差/容許 {ratio.max():.5f}（x = {int(np.argmax(ratio)) + 1}），"
          f"不過的 x 有 {int((margin < 0).sum())} 個")
    order = np.argsort(margin)[:8]
    print("   餘裕最小的 x：" + "，".join(f"{i + 1}({margin[i] / 2**64:.2e})" for i in order))
    return margin.min()


def rotation_t(margin_units, n_rot):
    eps = math.pi * margin_units / 2**64 / n_rot
    return eps, 0.56 * math.log2(1 / eps) + 5.3


def report(args):
    bits, base, angles, _ = load_bits(args.bits)
    xs = np.arange(1, MAX_X + 1, dtype=np.uint64)
    target, tol = reference(xs)
    err = errors(bits, base, angles, target)
    m = summarize(err, tol, "目前角度")
    eps, t = rotation_t(m, len(angles))
    print(f"  eps = {eps:.4e}，每個 rotation {t:.3f} T，共 {len(angles) * t / 4:.2f} Toffoli-eq")


# ---------------------------------------------------------------- fit（線性規劃）


def solve_lp(rows_s, rows_r, rows_tol, n_rot, bound):
    """max M  s.t.  |r + S·d| ≤ tol − M，|d_j| ≤ bound。單位：2^-64 圈，用 2^-40 縮放避免數值問題。"""
    from scipy.optimize import linprog
    scale = 2.0**-40
    s = rows_s.astype(np.float64)
    r = rows_r * scale
    t = rows_tol * scale
    k = len(r)
    # 變數：d_0..d_{n-1}, M；目標：min −M
    c = np.zeros(n_rot + 1)
    c[-1] = -1.0
    ones = np.ones((k, 1))
    a_ub = np.vstack([np.hstack([s, ones]), np.hstack([-s, ones])])
    b_ub = np.concatenate([t - r, t + r])
    bounds = [(-bound * scale, bound * scale)] * n_rot + [(None, None)]
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return res.x[:n_rot] / scale, res.x[-1] / scale


def fit(args):
    bits, base, angles, positions = load_bits(args.bits)
    xs = np.arange(1, MAX_X + 1, dtype=np.uint64)
    target, tol = reference(xs)
    err0 = errors(bits, base, angles, target)
    m0 = summarize(err0, tol, "目前角度")
    n0 = len(angles)
    # --drop：拿掉指定的 rotation（角度當成 0，LP 也不再用它）
    drop = sorted(set(args.drop))
    if drop:
        keep = [j for j in range(n0) if j not in drop]
        print(f"拿掉 rotation {drop}（權重 bit 的 qubit 還是照算，只是不轉）")
        bits, angles, positions = bits[keep], [angles[j] for j in keep], positions[keep]
        err0 = errors(bits, base, angles, target)
        summarize(err0, tol, "拿掉後、還沒重調")
    n = len(angles)

    r = err0.astype(np.float64)
    tolf = tol.astype(np.float64)
    # 一開始挑餘裕最小的一批 x，之後每輪把違反的 x 加進來（cutting plane）
    active = set(np.argsort(tolf - np.abs(r))[:args.start].tolist())
    s_t = bits.T  # (x, j)
    delta = np.zeros(n)
    for round_no in range(50):
        idx = np.array(sorted(active))
        delta, m_lp = solve_lp(s_t[idx], r[idx], tolf[idx], n, args.bound)
        new_err = r + s_t.astype(np.float64) @ delta if False else r + (bits.T @ delta)
        margin = tolf - np.abs(new_err)
        worst = np.argsort(margin)[:args.add]
        add = [i for i in worst.tolist() if margin[i] < m_lp * (1 - 1e-9) and i not in active]
        print(f"  第 {round_no} 輪：active {len(idx)}，LP 餘裕 {m_lp / 2**64:.4e}，"
              f"全部 x 的最小餘裕 {margin.min() / 2**64:.4e}，加入 {len(add)}", flush=True)
        if not add:
            break
        active.update(add)

    # 角度改成「原本 + delta」，四捨五入到 2^-64 圈，用分數寫回
    new_angles = []
    for a, d in zip(angles, delta):
        units = (half_turns_to_units(a) + int(round(d))) & MASK64
        new_angles.append(Fraction(units, 1 << 63))  # 半圈
    err1 = errors(bits, base, new_angles, target)
    m1 = summarize(err1, tol, "新角度")
    for label, m, k in (("目前", m0, n0), ("新", m1, n)):
        if m <= 0:
            print(f"  {label}：有 x 不過，不能用")
            continue
        eps, t = rotation_t(m, k)
        print(f"  {label}：rotation {k} 個，eps {eps:.4e}，每個 {t:.3f} T，rotation 共 {k * t / 4:.2f} Toffoli-eq")
    for j, (a, b) in enumerate(zip(angles, new_angles)):
        print(f"    rot {j:2}（行 {positions[j]}）：{float(a):.15f} → {float(b):.15f}")

    lines = read_kmx_lines(args.circuit)
    body_index = [i for i, line in enumerate(lines) if not is_declaration(line)]
    for j, pos in enumerate(positions):
        i = body_index[pos]
        parts = lines[i].split()
        lines[i] = f"{parts[0]} {parts[1]} {new_angles[j].numerator}/{new_angles[j].denominator}"
    all_rot = rotation_positions([line for line in lines if not is_declaration(line)])
    removed = {body_index[all_rot[j]] for j in drop}
    lines = [line for i, line in enumerate(lines) if i not in removed]
    write_circuit(lines, args.out)


def write_circuit(lines, out):
    """kmx 的角度可以寫成分數嗎？不確定，所以轉成有限小數（分母是 2 的次方，一定寫得完）。"""
    fixed = []
    for line in lines:
        if line.startswith("Z_POW") and "/" in line.split()[2]:
            parts = line.split()
            fixed.append(" ".join(parts[:2] + [exact_decimal(Fraction(parts[2]))] + parts[3:]))
        else:
            fixed.append(line)
    circuit = km.Circuit("\n".join(fixed))
    circuit.to_file(str(out), format="kmb" if str(out).endswith(".kmb") else "kmx")
    print(f"寫到 {out}")


def exact_decimal(f):
    """分母是 2 的次方的分數 → 完整的十進位小數字串。"""
    d = f.denominator
    k = d.bit_length() - 1
    assert d == 1 << k
    scaled = f.numerator * 5**k  # f = scaled / 10^k
    sign = "-" if scaled < 0 else ""
    digits = str(abs(scaled)).rjust(k + 1, "0")
    return f"{sign}{digits[:-k] or '0'}.{digits[-k:]}" if k else f"{sign}{digits}"


# ---------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("collect")
    p.add_argument("circuit")
    p.add_argument("bits")
    p.add_argument("--batch", type=int, default=1 << 16)
    p.add_argument("--seed", type=int, default=1)
    p = sub.add_parser("report")
    p.add_argument("circuit")
    p.add_argument("bits")
    p = sub.add_parser("fit")
    p.add_argument("circuit")
    p.add_argument("bits")
    p.add_argument("out")
    p.add_argument("--start", type=int, default=4000, help="一開始放進 LP 的 x 個數")
    p.add_argument("--add", type=int, default=2000, help="每輪最多加入的 x 個數")
    p.add_argument("--drop", type=lambda t: [int(v) for v in t.split(",") if v], default=[],
                   help="拿掉的 rotation 編號（逗號分隔，0 起算，依電路順序）")
    p.add_argument("--bound", type=float, default=2.0**40, help="每個角度最多改多少（2^-64 圈）")
    args = parser.parse_args()
    {"collect": collect, "report": report, "fit": fit}[args.cmd](args)


if __name__ == "__main__":
    main()
