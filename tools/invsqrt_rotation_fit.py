"""invsqrt 的 rotation 區塊：探測、重新擬合角度、改寫電路（issue #17）。

官方驗證程式怎麼算 rotation 的成本（verifiers/invsqrt/verify_submission_invsqrt.py）：
  - 第 304 行：rotation 數 = 模擬器「實際執行」的 Z_POW（Clifford 階層 >= 4）次數，
    第 319 行再除以 shot 數，所以是每 shot 平均。
  - 第 295、313 行：min_margin = 所有 shot 的 tol(x) - |誤差(x)| 取最小（單位 2^-64 圈）。
  - 第 320 行：eps = pi * min_margin / 2^64 / n_rot，每個 rotation 平分剩下的容許誤差。
  - 第 149、323 行：每個 rotation 花 0.56 log2(1/eps) + 5.3 個 T，第 324 行 C = Toffoli + T/4。

電路裡的相位可以寫成
    相位(x) = base(x) + sum_j theta_j * b_j(x)
b_j(x) 是第 j 個 rotation 作用的 qubit 在那一刻的值（0 或 1），theta_j 是它的角度。
rotation 的價錢和角度無關，所以角度可以自由調：用線性規劃讓 min_margin 最大，
或拿掉幾個 rotation 再調其他角度。

用法：
  # 1. 探測：模擬全部 3,133,452 個 x，記下每個 rotation 的 b_j(x) 與 base(x)（約 1 分鐘）
  .venv/bin/python tools/invsqrt_rotation_fit.py probe 電路.kmb out/rotfit/probe.npz

  # 2. 擬合：印出目前的 margin、重新擬合後的 margin、拿掉 1–3 個 rotation 的結果
  .venv/bin/python tools/invsqrt_rotation_fit.py fit out/rotfit/probe.npz --max-drop 3 --json out/rotfit/fit.json

  # 3. 改寫：套用某一組擬合結果，寫出新電路（之後用 scripts/experiment.py 驗）
  .venv/bin/python tools/invsqrt_rotation_fit.py apply 電路.kmb out/rotfit/fit.json 0 out/rotfit/new.kmb

記憶體：probe 每個 worker 只模擬 4096 個 shot，整個程式約 1 GB 以內。
"""

import argparse
import io
import json
import math
import multiprocessing as mp
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

DATA = Path.home() / ".datasets/google-vqcc/data"
sys.path.append(str(DATA / "verifiers"))

import kickmix as km  # noqa: E402
from invsqrt import verify_submission_invsqrt as inv  # noqa: E402

SPEC = inv.ProblemSpecInvSqrt.for_n_p(10)
MAX_X = SPEC.max_x
UNIT = 2.0**-64  # 相位單位：2^-64 圈（和官方驗證程式一樣）
BATCH = 4096


# ---------------------------------------------------------------- 讀電路


def kmx_lines(path):
    """把電路轉成 kmx 文字，一行一條。"""
    circuit = km.Circuit.from_file(str(path))
    text = io.StringIO()
    circuit.to_file(text, format="kmx")
    return circuit, text.getvalue().splitlines()


def is_rotation(line):
    """這行是不是要計費的 rotation（Z_POW 而且不是 Clifford / T）。"""
    parts = line.split()
    if not parts or parts[0] != "Z_POW":
        return False
    return inv.z_pow_class(Fraction(parts[2])) == "rotation"


def rotation_sites(lines):
    """所有 rotation 的 (行號, qubit 編號, 角度[半圈])。

    只處理沒有條件的 rotation；條件式的 rotation 不能拿來切電路。
    也確認 rotation 不在 PUSH_CONDITION 區塊裡。
    """
    sites = []
    depth = 0
    for i, line in enumerate(lines):
        if line.startswith("PUSH_CONDITION"):
            depth += 1
        elif line.startswith("POP_CONDITION"):
            depth -= 1
        elif is_rotation(line):
            if " if " in line or depth:
                raise ValueError(f"第 {i} 行是條件式 rotation，這個工具不處理：{line}")
            parts = line.split()
            sites.append((i, int(parts[1][1:]), Fraction(parts[2])))
    return sites


def half_turns_text(half_turns):
    """角度（半圈，分母是 2 的次方）寫成精確的十進位字串。"""
    n, d = half_turns.numerator, half_turns.denominator
    assert d & (d - 1) == 0, "分母要是 2 的次方"
    whole, rest = divmod(n, d)
    if rest == 0:
        return f"{whole}.0"
    k = d.bit_length() - 1
    digits = str(rest * 5**k).rjust(k, "0").rstrip("0")
    return f"{whole}.{digits}"


def units_to_half_turns(units):
    """2^-64 圈的整數（取 mod 1 圈）→ 半圈，落在 [0, 2)。"""
    return Fraction(int(units) % 2**64, 2**63)


# ---------------------------------------------------------------- 探測


_PIECES = None  # fork 給 worker 用：切好的電路片段


def _probe_chunk(task):
    """模擬 x = start..stop-1，回傳 (bits, base_units, 檢查結果)。"""
    start, stop, seed = task
    pieces, x_ids, scratch_ids, site_qubits = _PIECES
    xs = np.arange(start, stop, dtype=np.uint64)
    n = len(xs)
    sim = km.Simulator(batch_size=BATCH, debug_print=False, counting_operations=False, seed=seed)
    padded = np.concatenate([xs, np.ones(BATCH - n, dtype=np.uint64)])  # 不足 BATCH 的補 x=1
    sim.write_across_shots(x_ids, inv.to_bits(padded, SPEC.width))

    bits = np.zeros(BATCH, dtype=np.uint64)
    for j, piece in enumerate(pieces):
        sim.do(piece)
        if j < len(site_qubits):
            # 片段 j 跑完，下一條就是第 j 個 rotation：記下它的 qubit 值
            value = sim.read_across_shots(km.q(site_qubits[j]))
            bits |= value.astype(np.uint64) << np.uint64(j)

    restored = np.array_equal(inv.from_bits(sim.read_across_shots(x_ids)), padded)
    clean = not sim.read_across_shots(scratch_ids).any()
    phase = np.array([inv.half_turns_to_units(sim.read_shot_phase(i)) for i in range(n)],
                     dtype=np.uint64)
    return bits[:n], phase, restored and clean


def probe(args):
    global _PIECES
    circuit, lines = kmx_lines(args.circuit)
    sites = rotation_sites(lines)
    print(f"電路 {args.circuit}：{circuit.num_qubits} qubit，{len(sites)} 個 rotation")

    # 在每個 rotation 的位置切開；rotation 本身不放進任何片段（相位只留 base）。
    cuts = [i for i, _, _ in sites]
    bounds = [0] + cuts + [len(lines)]
    pieces = []
    for a, b in zip(bounds, bounds[1:]):
        a = a if a == 0 else a + 1  # 跳過 rotation 那一行
        pieces.append(km.Circuit("\n".join(lines[a:b])))

    x_reg, scratch = inv.validate_registers(circuit, SPEC)
    _PIECES = (pieces, x_reg, scratch, [q for _, q, _ in sites])

    stop = args.max_x + 1
    tasks = [(s, min(s + BATCH, stop), args.seed + s) for s in range(1, stop, BATCH)]
    with mp.get_context("fork").Pool(args.workers) as pool:
        results = pool.map(_probe_chunk, tasks, chunksize=4)

    bits = np.concatenate([r[0] for r in results])
    phase = np.concatenate([r[1] for r in results])
    if not all(r[2] for r in results):
        raise SystemExit("x 沒還原或 scratch 沒歸零：電路切開後跑壞了")

    xs = np.arange(1, stop, dtype=np.uint64)
    target, tol = inv.reference_values(SPEC, xs)
    base = (phase - target).view(np.int64)  # 沒有 rotation 時的誤差（會很大，mod 1 圈）
    angles = [str(t) for _, _, t in sites]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, bits=bits, base=base, tol=tol,
                        sites=np.array([[i, q] for i, q, _ in sites]), angles=np.array(angles))
    print(f"寫出 {out}（{len(xs)} 個 x）")

    # 用原本的角度重算誤差，對照官方驗證的 min_margin
    theta = np.array([inv.half_turns_to_units(t) for _, _, t in sites], dtype=np.uint64)
    error = errors_exact(base, bits, theta)
    report_margin("原本的角度", error, tol, len(sites))


# ---------------------------------------------------------------- 誤差與成本


def errors_exact(base, bits, theta):
    """誤差(x) = base(x) + sum_j theta_j b_j(x)，uint64 運算自動 mod 1 圈，回傳 int64。"""
    total = base.view(np.uint64).copy()
    for j, t in enumerate(theta):
        on = ((bits >> np.uint64(j)) & np.uint64(1)).astype(bool)
        total[on] += np.uint64(t)
    return total.view(np.int64)


def margins(error, tol):
    """每個 x 的 tol - |誤差|（單位 2^-64 圈，可能是負的）。"""
    used = np.abs(error.astype(np.float64))
    return tol.astype(np.float64) - used


def rotation_cost(n_rot, min_margin_units):
    """rotation 區塊的 Toffoli-eq/shot，算法同官方驗證程式第 320–324 行。"""
    if n_rot == 0:
        return 0.0
    if min_margin_units <= 0:
        return float("inf")  # 有 x 超出容許誤差：驗證會 FAIL
    eps = math.pi * min_margin_units * UNIT / n_rot
    return n_rot * inv.rotation_t_count(eps) / inv.T_PER_TOFFOLI


def report_margin(label, error, tol, n_rot):
    m = margins(error, tol)
    i = int(np.argmin(m))
    ratio = np.abs(error.astype(np.float64)) / tol
    k = int(np.argmax(ratio))
    print(f"  {label}：min_margin {m[i] * UNIT:.4e} 圈（x = {i + 1}），"
          f"最大 誤差/容許 {ratio[k]:.5f}（x = {k + 1}），"
          f"rotation {n_rot} 個 = {rotation_cost(n_rot, m[i]):.3f} Toffoli-eq/shot")
    return m[i]


# ---------------------------------------------------------------- 擬合（線性規劃）


def fit_angles(base, bits, tol, theta0, keep, log=print, rounds=30):
    """固定 keep 以外的 rotation（拿掉，角度 0），調 keep 的角度讓 min_margin 最大。

    變數：keep 裡每個 rotation 的角度改變量 d_j，加上 M（min_margin）。
    限制：對每個 x，|e0(x) + sum_j d_j b_j(x)| <= tol(x) - M。
    e0 是「原本角度、拿掉不要的 rotation」時的誤差，數值小，線性規劃好算。
    x 有 313 萬個，用 cutting plane：先放 margin 最小的幾千個，解完再檢查全部，
    把違反的加進去，直到全部滿足。
    """
    from scipy.optimize import linprog

    theta = np.array(theta0, dtype=np.uint64).copy()
    for j in range(len(theta)):
        if j not in keep:
            theta[j] = 0
    e0 = errors_exact(base, bits, theta).astype(np.float64)
    tolf = tol.astype(np.float64)
    keep = sorted(keep)
    # 每個 x 的 b_j（只要 keep 的那幾欄），float 矩陣只在挑出的 x 上建
    def rows(idx):
        return np.stack([((bits[idx] >> np.uint64(j)) & np.uint64(1)).astype(np.float64)
                         for j in keep], axis=1)

    scale = 2.0**24  # 線性規劃用 2^-40 圈當單位，數字大小比較好
    m0 = tolf - np.abs(e0)
    active = np.argsort(m0)[:4000]
    d = np.zeros(len(keep))
    for r in range(rounds):
        a = rows(active)
        n = len(active)
        # 變數 [d_1..d_k, M]，目標：最大化 M → 最小化 -M
        c = np.zeros(len(keep) + 1)
        c[-1] = -1.0
        ones = np.ones((n, 1))
        a_ub = np.vstack([np.hstack([a, ones]), np.hstack([-a, ones])])
        b_ub = np.concatenate([(tolf[active] - e0[active]), (tolf[active] + e0[active])]) / scale
        res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=[(None, None)] * (len(keep) + 1),
                      method="highs")
        if res.status != 0:
            raise RuntimeError(f"線性規劃失敗：{res.message}")
        d = res.x[:-1] * scale
        # 檢查全部 x（浮點數估計，最後再用整數精確算一次）
        shift = np.zeros(len(e0))
        for col, j in enumerate(keep):
            on = ((bits >> np.uint64(j)) & np.uint64(1)).astype(bool)
            shift[on] += d[col]
        m = tolf - np.abs(e0 + shift)
        worst = m.min()
        lp_m = res.x[-1] * scale
        log(f"    第 {r + 1} 輪：{n} 個 x，LP 的 M = {lp_m * UNIT:.4e}，全部 x 的 min = {worst * UNIT:.4e}")
        if worst >= lp_m - 1e-6 * abs(lp_m) - 2**12:
            break
        new = np.argsort(m)[:2000]
        active = np.union1d(active, new)

    # 角度取整數（2^-64 圈），再精確算誤差
    for col, j in enumerate(keep):
        theta[j] = np.uint64((int(theta[j]) + int(round(d[col]))) % 2**64)
    error = errors_exact(base, bits, theta)
    return theta, error


def fit(args):
    data = np.load(args.probe)
    bits, base, tol = data["bits"], data["base"], data["tol"]
    angles = [Fraction(a) for a in data["angles"]]
    n = len(angles)
    theta0 = np.array([inv.half_turns_to_units(a) for a in angles], dtype=np.uint64)

    print(f"{n} 個 rotation，{len(base)} 個 x")
    m_now = report_margin("原本的角度", errors_exact(base, bits, theta0), tol, n)

    # 每個 rotation 的權重：|角度|（圈），小的最不重要
    weight = [abs(((int(t) + 2**63) % 2**64) - 2**63) * UNIT for t in theta0]
    order = sorted(range(n), key=lambda j: weight[j])
    print("  最小的 5 個 rotation：" + "，".join(f"#{j} {weight[j]:.3e} 圈" for j in order[:5]))

    results = []
    for drop in range(0, args.max_drop + 1):
        dropped = order[:drop]
        keep = [j for j in range(n) if j not in dropped]
        print(f"拿掉 {drop} 個（{dropped}），重新擬合 {len(keep)} 個角度：")
        theta, error = fit_angles(base, bits, tol, theta0, keep)
        m = report_margin("擬合後", error, tol, len(keep))
        cost = rotation_cost(len(keep), m)
        results.append({
            "dropped": dropped,
            "n_rot": len(keep),
            "min_margin_turns": float(m * UNIT),
            "rotation_toffoli_eq": cost,
            "theta_units": [str(int(t)) for t in theta],
        })
    base_cost = rotation_cost(n, m_now)
    print()
    print(f"{'拿掉':>4} {'n_rot':>5} {'min_margin(圈)':>15} {'rotation Tof-eq':>16} {'差':>9}")
    print(f"{'原本':>4} {n:>5} {m_now * UNIT:>15.4e} {base_cost:>16.3f} {0:>9.3f}")
    for r in results:
        print(f"{len(r['dropped']):>4} {r['n_rot']:>5} {r['min_margin_turns']:>15.4e} "
              f"{r['rotation_toffoli_eq']:>16.3f} {r['rotation_toffoli_eq'] - base_cost:>9.3f}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(results, indent=1))
        print(f"寫出 {args.json}")


# ---------------------------------------------------------------- 改寫電路


def apply(args):
    circuit, lines = kmx_lines(args.circuit)
    sites = rotation_sites(lines)
    result = json.loads(Path(args.fit_json).read_text())[args.index]
    theta = [int(t) for t in result["theta_units"]]
    dropped = set(result["dropped"])
    out_lines = list(lines)
    for j, (i, q, _) in enumerate(sites):
        if j in dropped:
            out_lines[i] = None  # 拿掉這個 rotation
        else:
            out_lines[i] = f"Z_POW q{q} {half_turns_text(units_to_half_turns(theta[j]))}"
    new = km.Circuit("\n".join(l for l in out_lines if l is not None))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new.to_file(str(out), format="kmb")
    print(f"寫出 {out}：拿掉 {sorted(dropped)}，{len(sites) - len(dropped)} 個 rotation")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe", help="模擬全部 x，記下 b_j(x) 與 base(x)")
    p.add_argument("circuit")
    p.add_argument("out")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-x", type=int, default=MAX_X)
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(func=probe)
    f = sub.add_parser("fit", help="線性規劃重新擬合角度")
    f.add_argument("probe")
    f.add_argument("--max-drop", type=int, default=3)
    f.add_argument("--json")
    f.set_defaults(func=fit)
    a = sub.add_parser("apply", help="套用擬合結果，寫出新電路")
    a.add_argument("circuit")
    a.add_argument("fit_json")
    a.add_argument("index", type=int, help="fit 的 JSON 裡第幾組（0 = 不拿掉）")
    a.add_argument("out")
    a.set_defaults(func=apply)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
