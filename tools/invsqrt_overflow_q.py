"""invsqrt 相位誤差的溢位項 q（issue #48）。

公開審計 notebook 說 19ac00a3 的相位誤差可以寫成
    Vc − V* = q·2^k + (r_cur − r*)，q ∈ {−3..4}
這個工具在全部 x 上重現它，並估計「把 q 算出來再載入相位」最多能省多少。

名詞（單位都是 2^-36 圈 =「1 格」）：
  k       正規化的 class：m = x·4^k ∈ [2^20, 2^22)
  Vc      33 個 rotation 實際載入的整數（rotation j 的 bit 乘 2^(36−m_j)）
  V*      理想值：相位 = base − V，所以 V* = (base·2^33 − 2^36/√x) mod 2^36（實數）
  r_cur   Vc 裡權重 < 2^k 的部分（class k 的位移把 y 的位元繞到最低幾格，是垃圾）
  r*      V* mod 2^k（目標在 2^k 以下的部分，含捨入）
  q       (Vc − r_cur)/2^k − floor(V*/2^k)：載入的高位比理想多了幾個 2^k

子指令：
  decompose BITS                 從 angle_fit 的 bits.npz 驗證分解，列出每個 k 的 q 範圍與變異數比例
  wires CIRCUIT BITS POINT       每個 class 的最低幾個載入 bit 是指令 POINT 之前哪些 qubit 的 XOR
  support CIRCUIT BITS POINT     q 要看幾條線才決定得了（貪婪挑線、條件熵，全部 x）
  bound BITS                     上限：假設 c·2^k（c 整數）可以免費算好、載入，LP 重擬角度後的 rotation 成本

用法：
  K=~/.datasets/vqcc-public/ozertuu-quantum-sim-linalg-cache/invsqrt.kmb
  .venv/bin/python tools/invsqrt_angle_fit.py collect $K out/q48/bits.npz
  .venv/bin/python tools/invsqrt_overflow_q.py decompose out/q48/bits.npz
  .venv/bin/python tools/invsqrt_overflow_q.py wires $K out/q48/bits.npz 9196
  .venv/bin/python tools/invsqrt_overflow_q.py support $K out/q48/bits.npz 10577 --k0
  .venv/bin/python tools/invsqrt_overflow_q.py bound out/q48/bits.npz --drop 35,36 --new-rot 3

記憶體：support 約 1.5 GiB，其他 < 1 GiB。
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from invsqrt_angle_fit import MAX_X, errors, load_bits, reference, rotation_t, solve_lp  # noqa: E402

GRID = 2.0**28  # 1 格 = 2^-36 圈 = 2^28 個 2^-64 圈
REF_ROT_COST = 235.84  # 19ac00a3 的 rotation 區塊（Toffoli-eq/shot）


# ---------------------------------------------------------------- 共用


def classes(n=MAX_X):
    """每個 x 的 k（m = x·4^k ∈ [2^20, 2^22)）。"""
    x = np.arange(1, n + 1, dtype=np.int64)
    k = np.zeros(n, dtype=np.int64)
    done = np.zeros(n, dtype=bool)
    for kk in range(12):
        hit = ~done & (x * 4**kk >= 2**20)
        k[hit] = kk
        done |= hit
    return k


def nominal_m(angles):
    """rotation 角度 −2^-m 圈（擬合過，不是精確的 2 的次方）→ m。"""
    return np.array([round(-math.log2(float((2 - a) / 2))) for a in angles])


def decompose_all(bits, base, angles):
    """回傳 dict：k、m、q、r_cur、r*、e（全部以「格」為單位，e = 相位 − 目標）。"""
    k = classes()
    ms = nominal_m(angles)
    lo = np.zeros(MAX_X, np.int64)
    hi = np.zeros(MAX_X, np.int64)
    for j, m in enumerate(ms):
        w = np.int64(1) << np.int64(36 - m)
        v = bits[j].astype(np.int64) * w
        small = w < (np.int64(1) << k)
        lo += np.where(small, v, 0)
        hi += np.where(small, 0, v)
    x = np.arange(1, MAX_X + 1, dtype=np.float64)
    c0 = base.astype(np.float64) * 2.0**33
    vstar = (c0 - 2.0**36 / np.sqrt(x)) % 2.0**36
    unit = 2.0**k
    hstar = np.floor(vstar / unit)
    rstar = vstar - hstar * unit
    span = 2.0 ** (36 - k)
    q = ((hi // (np.int64(1) << k) - hstar) + span / 2) % span - span / 2
    q = q.astype(np.int64)
    e = -(q * unit + lo - rstar)
    return {"k": k, "m": ms, "q": q, "r_cur": lo, "r_star": rstar, "e": e}


def snapshot(circuit_path, point):
    """全部 x 在指令 point 之前的 qubit 狀態，壓成 uint64（第 i bit = qi）。"""
    import kickmix as km
    from invsqrt_profile import load_lines
    from invsqrt_span_trace import start_simulator

    circuit, lines = load_lines(circuit_path)
    prefix = km.Circuit("\n".join(lines[:point]))
    nq = circuit.num_qubits
    allq = km.array([km.q(i) for i in range(nq)])
    weight = (np.uint64(1) << np.arange(nq, dtype=np.uint64))[:, None]
    out = np.zeros(MAX_X, dtype=np.uint64)
    xs = np.arange(1, MAX_X + 1, dtype=np.uint64)
    step = 1 << 16
    for begin in range(0, MAX_X, step):
        batch = xs[begin:begin + step]
        sim = start_simulator(batch, 7 + begin)
        sim.do(prefix)
        out[begin:begin + len(batch)] = (sim.read_across_shots(allq).astype(np.uint64) * weight).sum(axis=0)
    return out, nq


def qubit_bits(state, nq):
    return ((state[None, :] >> np.arange(nq, dtype=np.uint64)[:, None]) & np.uint64(1)).astype(np.uint8)


# ---------------------------------------------------------------- decompose


def cmd_decompose(args):
    bits, base, angles, _ = load_bits(args.bits)
    d = decompose_all(bits, base, angles)
    target, _ = reference(np.arange(1, MAX_X + 1, dtype=np.uint64))
    exact = errors(bits, base, [a for a in angles], target).astype(np.float64) / GRID
    # 分解用名目權重（精確 2 的次方）；實際角度被 LP 微調過，差異另列一欄
    k, q, e = d["k"], d["q"], d["e"]
    resid = e + q * 2.0**k + d["r_cur"] - d["r_star"]
    print(f"分解自洽（應為 0）：max |e + q·2^k + r_cur − r*| = {np.abs(resid).max():.2e} 格")
    vals, cnt = np.unique(q, return_counts=True)
    print("q 分布：" + "，".join(f"{v}: {c}" for v, c in zip(vals.tolist(), cnt.tolist())))
    ek = -e / 2.0**k
    rest = ek - q
    share = 1 - rest.var() / ek.var()
    print(f"(Vc − V*)/2^k 的變異數 {ek.var():.4f}；q 單獨的變異數 {q.var():.4f}；扣掉 q 後剩 {rest.var():.4f}"
          f"（q 解釋 {share * 100:.1f}%）")
    print(" k        x 個數   q 範圍     (r_cur − r*)/2^k     |e|/2^k 最大   |e|/tol 最大   名目−實際角度 最大（格）")
    _, tol = reference(np.arange(1, MAX_X + 1, dtype=np.uint64))
    ratio = np.abs(exact) * GRID / tol.astype(np.float64)
    for kk in range(int(k.max()) + 1):
        s = k == kk
        r = rest[s]
        print(f"{kk:2d} {s.sum():12d}   [{q[s].min():+d},{q[s].max():+d}]   [{r.min():+.3f}, {r.max():+.3f}]"
              f"      {np.abs(ek[s]).max():.3f}        {ratio[s].max():.5f}      {np.abs(e - exact)[s].max():.3f}")
    if args.out:
        np.savez_compressed(args.out, **d)
        print(f"存到 {args.out}")


# ---------------------------------------------------------------- wires


def cmd_wires(args):
    """每個 class，用取樣解 GF(2)：載入 bit = 哪些 qubit 的 XOR（加常數）。"""
    bits, base, angles, _ = load_bits(args.bits)
    ms = nominal_m(angles)
    k = classes()
    state, nq = snapshot(args.circuit, args.point)
    rng = np.random.default_rng(1)
    order = np.argsort(-ms)[:args.deepest]
    x = np.arange(1, MAX_X + 1)
    print(f"指令 {args.point} 之前；每格：m（權重 2^(36−m) 格）= qubit 的 XOR（~ 表示加 1）")
    for kk in range(args.kmax + 1):
        idx = np.flatnonzero((k == kk) & (x >= 4))
        pick = rng.choice(idx, min(3000, len(idx)), replace=False)
        qb = qubit_bits(state[pick], nq).astype(bool)
        row = []
        for j in order:
            sol = solve_xor(qb, bits[j, pick])
            if sol is None:
                row.append(f"m{ms[j]}=?")
            else:
                used, const = sol
                row.append(f"m{ms[j]}=" + ("~" if const else "") + ("^".join(f"q{i}" for i in used) or "0"))
        print(f"  k={kk}: " + "  ".join(row))


def solve_xor(cols, target):
    """cols (n, s) bool，target (s,) bool；有解回傳 (index 清單, 常數)。"""
    n, s = cols.shape
    a = np.concatenate([cols, np.ones((1, s), bool), target[None, :]], axis=0).T.copy()
    row, piv = 0, []
    for c in range(n + 1):
        hit = np.flatnonzero(a[row:, c])
        if len(hit) == 0:
            continue
        r = hit[0] + row
        a[[row, r]] = a[[r, row]]
        mask = a[:, c].copy()
        mask[row] = False
        a[mask] ^= a[row]
        piv.append(c)
        row += 1
        if row == s:
            break
    if a[row:, -1].any():
        return None
    sol = np.zeros(n + 1, bool)
    for i, c in enumerate(piv):
        sol[c] = a[i, -1]
    return [i for i in range(n) if sol[i]], bool(sol[n])


# ---------------------------------------------------------------- support


def entropy_given(key, q, n):
    """H(q | key) 與「q 被 key 唯一決定」的 x 比例。"""
    _, inv, cnt_g = np.unique(key, return_inverse=True, return_counts=True)
    _, cnt_j = np.unique(inv.astype(np.int64) * 8 + q, return_counts=True)
    h = (-(cnt_j * np.log2(cnt_j / n)).sum() + (cnt_g * np.log2(cnt_g / n)).sum()) / n
    lo = np.full(len(cnt_g), 99)
    hi = np.full(len(cnt_g), -99)
    np.minimum.at(lo, inv, q)
    np.maximum.at(hi, inv, q)
    return h, (lo == hi)[inv].mean(), inv


def cmd_support(args):
    bits, base, angles, _ = load_bits(args.bits)
    d = decompose_all(bits, base, angles)
    state, nq = snapshot(args.circuit, args.point)
    keep = np.arange(1, MAX_X + 1) >= 4
    if args.k0:
        keep &= d["k"] == 0
    q = (d["q"][keep] + 3).astype(np.int64)
    qb = qubit_bits(state[keep], nq)
    n = len(q)
    free = [i for i in range(nq) if qb[i].min() != qb[i].max()]
    key = np.zeros(n, np.int64)
    h, _, _ = entropy_given(key, q, n)
    print(f"指令 {args.point} 之前，{'k = 0' if args.k0 else '全部'} {n} 個 x：H(q) = {h:.3f} bit，非常數 qubit {len(free)} 條")
    chosen = []
    while len(chosen) < len(free):
        best = None
        for i in free:
            if i in chosen:
                continue
            hh, det, inv = entropy_given(key * 2 + qb[i], q, n)
            if best is None or hh < best[0]:
                best = (hh, det, i, inv)
        hh, det, i, inv = best
        chosen.append(i)
        key = inv.astype(np.int64)
        print(f"  {len(chosen):2d} 條（+q{i:<2d}）H = {hh:.4f} bit，q 被唯一決定的 x {det * 100:6.2f}%", flush=True)
        if hh < 1e-12:
            break


# ---------------------------------------------------------------- bound


def lp_margin(bits_k, r, tolf, rounds=40, start=6000, add=3000):
    """cutting-plane LP：max min_x (tol − |r + S·δ|)。回傳最小餘裕（2^-64 圈）。"""
    n = bits_k.shape[0]
    active = set(np.argsort(tolf - np.abs(r))[:start].tolist())
    margin = tolf - np.abs(r)
    for _ in range(rounds):
        idx = np.array(sorted(active))
        delta, m_lp = solve_lp(bits_k.T[idx], r[idx], tolf[idx], n, 2.0**40)
        margin = tolf - np.abs(r + bits_k.T.astype(np.float64) @ delta)
        worst = np.argsort(margin)[:add]
        more = [i for i in worst.tolist() if margin[i] < m_lp * (1 - 1e-9) and i not in active]
        if not more:
            break
        active.update(more)
    return margin.min()


def cmd_bound(args):
    bits, base, angles, _ = load_bits(args.bits)
    ms = nominal_m(angles)
    k = classes()
    target, tol = reference(np.arange(1, MAX_X + 1, dtype=np.uint64))
    tolf = tol.astype(np.float64)
    keep = [j for j in range(len(angles)) if ms[j] not in args.drop]
    b = bits[keep]
    e = errors(b, base, [angles[j] for j in keep], target).astype(np.float64)
    unit = 2.0**k * GRID
    # 理想修正：每個 x 選最近的整數 c，載入 −c·2^k（只修 k ≤ kmax）
    c = np.clip(np.round(e / unit), -args.cmax, args.cmax)
    c[k > args.kmax] = 0
    if args.no_correction:
        c[:] = 0
    m = lp_margin(b, e - c * unit, tolf)
    n = len(keep) + args.new_rot
    label = (f"拿掉 m={sorted(args.drop)}，" if args.drop else "") + \
        ("不修正" if args.no_correction else f"理想修正 c·2^k（k ≤ {args.kmax}，|c| ≤ {args.cmax}）") + \
        f"，新增 rotation {args.new_rot}"
    if m <= 0:
        print(f"{label}：不可行（最小餘裕 {m / 2**64:.3e} 圈）")
        return 1
    eps, t = rotation_t(m, n)
    total = n * t / 4
    print(f"{label}：最小餘裕 {m / 2**64:.4e} 圈 = {m / GRID:.3f} 格，rotation {n} 個 × {t:.3f} T"
          f" = {total:.2f} Toffoli-eq（相對 19ac00a3 {total - REF_ROT_COST:+.2f}；還沒算 q 的計算與載入的 Toffoli）")
    return 0


# ---------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("decompose")
    p.add_argument("bits")
    p.add_argument("--out", help="把 k、q、r_cur、r* 存成 npz")
    p = sub.add_parser("wires")
    p.add_argument("circuit")
    p.add_argument("bits")
    p.add_argument("point", type=int)
    p.add_argument("--kmax", type=int, default=3)
    p.add_argument("--deepest", type=int, default=6, help="看權重最小的幾個 rotation")
    p = sub.add_parser("support")
    p.add_argument("circuit")
    p.add_argument("bits")
    p.add_argument("point", type=int)
    p.add_argument("--k0", action="store_true", help="只看 k = 0 的 x")
    p = sub.add_parser("bound")
    p.add_argument("bits")
    p.add_argument("--drop", type=lambda t: [int(v) for v in t.split(",") if v], default=[],
                   help="拿掉的 rotation（用 m 表示，權重 2^-m 圈），例如 35,36")
    p.add_argument("--kmax", type=int, default=99, help="只修正 k ≤ kmax 的 x")
    p.add_argument("--cmax", type=int, default=4)
    p.add_argument("--new-rot", type=int, default=0, help="載入 q 需要的新 rotation 數（加進 n_rot 計價）")
    p.add_argument("--no-correction", action="store_true")
    args = parser.parse_args()
    return {"decompose": cmd_decompose, "wires": cmd_wires, "support": cmd_support, "bound": cmd_bound}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main() or 0)
