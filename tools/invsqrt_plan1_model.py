"""invsqrt 新架構「方案一」的位元精確定點模型（issue #27）。

方案一（Gemini 腦力激盪，見 #4）：
  1. 正規化：m = x·2^e ∈ [2^21, 2^22)（1-bit，e = 2k + p）；也可選 2-bit（m = x·4^k ∈ [2^20, 2^22)）
  2. 短開根號：s = clamp(round(√m / 16), smin, smax)，7 bit；r = m − 256 s²（有號整數，精確）
  3. u = r / (16 s)²，用兩次「除以 s」的長除法算到 U 個小數位（每次都是 floor）
  4. 多項式 N = c_p·(c0 + c1 u + c2 u² + c3 u³)，係數四捨五入到 Bc 個小數位，c_p = 1 或 √2（由 p 選）
     terms 模式（預設）：c1·u、c2·u_hi²、c3·u_hi³ 各自 floor 到 W 個小數位，u² 只用 u 的前 u2_bits 個
     小數位、u³ 只用前 u3_bits 個（電路只要算這麼寬的平方與立方）；horner 模式：Horner 每步 floor
  5. 相位 φ = 2^k · N / (16 s)，一次長除法，直接對齊到絕對位元 2^-B（最樂觀：不算 k 平移的成本）
  6. 33 個 rotation 權重 2^-4..2^-36；2^-1..2^-3 是 Clifford／T

對全部 3,133,452 個 x 用 numpy 整數運算重做每一步的捨入，誤差和官方驗證程式一樣用 2^-64 圈為單位比較，
回報 max |誤差|/tol、min_margin、以及 rotation 的 eps 與每個 rotation 的 T 數。

用法：
  .venv/bin/python tools/invsqrt_plan1_model.py report                 # 預設位寬，列出誤差來源拆解
  .venv/bin/python tools/invsqrt_plan1_model.py report --u-bits 24 --w-bits 28
  .venv/bin/python tools/invsqrt_plan1_model.py search                 # 掃位寬，找能過關的最小組合
  .venv/bin/python tools/invsqrt_plan1_model.py report --s-mode odd    # 方案二：最接近的奇數 s
  .venv/bin/python tools/invsqrt_plan1_model.py search --norm 2 --fit half  # 2-bit 正規化、c1 = −1/2

search 逐一把 u_bits、u_split、w_bits、coef_bits、u2_bits、u3_bits 二分降到剛好還過關（門檻 --limit，
預設 max |誤差|/tol ≤ 0.9），再合起來確認。暫存器寬度（r、q1、u、N）給 tools/invsqrt_plan_cost.py 用。

記憶體：每個 x 一個 int64，約十幾個陣列，< 1 GiB。目標值第一次算約 1 秒，存在 out/plan1/target.npz。
"""

import argparse
import dataclasses
import math
import time
from pathlib import Path

import numpy as np

N_P = 10
MAX_X = 3 * (2**N_P - 2) ** 2  # 3,133,452
PRECISION_BITS = 24
CACHE = Path("out/plan1/target.npz")


# ---------------------------------------------------------------- 官方的目標值與容許值


def reference(max_x=MAX_X):
    """和官方 reference_values 一樣：target、tol（uint64，單位 2^-64 圈）。結果會快取。"""
    if CACHE.exists():
        data = np.load(CACHE)
        if len(data["target"]) == max_x:
            return data["target"], data["tol"]
    t0 = time.time()
    rs = [math.isqrt((1 << 130) // x) for x in range(1, max_x + 1)]
    mask = (1 << 64) - 1
    target = np.array([((r + 1) >> 1) & mask for r in rs], dtype=np.uint64)
    tol = np.array([min(r >> (PRECISION_BITS + 1), 1 << 63) for r in rs], dtype=np.uint64)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, target=target, tol=tol)
    print(f"（目標值算了 {time.time() - t0:.1f} 秒，存到 {CACHE}）")
    return target, tol


# ---------------------------------------------------------------- 參數


@dataclasses.dataclass
class Params:
    norm: int = 1  # 1：m ∈ [2^21, 2^22)；2：m ∈ [2^20, 2^22)
    s_bits: int = 7
    s_mode: str = "round"  # round / floor / odd（方案二）
    clamp_lo: int = 91  # s 的下限（norm=1 時 √m/16 ≥ 90.5）
    clamp_hi: int = 127  # s 的上限（7 bit）
    u_mode: str = "twodiv"  # twodiv：兩次除以 s 各 floor；exact：一次 floor；float：不量化
    u_split: int = 12  # 第一次除法多算幾個小數位（其餘給第二次）
    u_bits: int = 26  # u 的小數位數 U
    degree: int = 3
    coef_bits: int = 28  # 係數的小數位數 Bc（None 表示不量化）
    w_bits: int = 28  # Horner 乘積 floor 到幾個小數位 W（None 表示不截斷）
    out_bits: int = 36  # 相位最低位 2^-B
    out_mode: str = "round"  # floor / round（被除數加半個除數，近似免費）
    fit: str = "cheb"  # cheb：Chebyshev 節點插值（近 minimax）；taylor；half：c1 固定 −1/2，其餘重擬合
    poly_mode: str = "terms"  # terms：c0 + c1·u + c2·u_hi² + c3·u_hi³（各自截斷）；horner
    u2_bits: int = 21  # u² 只用 u 的前幾個小數位（terms 模式；|u| < 2^-6，所以有效位數少 6）
    u3_bits: int = 15  # u³ 只用 u 的前幾個小數位（terms 模式）


# ---------------------------------------------------------------- 各步驟


def normalize(xs, norm):
    """回傳 (m, k, p)：1/√x = 2^k (√2)^p / √m。"""
    lz = 22 - (np.floor(np.log2(xs.astype(np.float64))).astype(np.int64) + 1)  # x 前面的 0 個數
    if norm == 1:
        e = lz
        m = xs << e
        return m, e >> 1, e & 1
    k = lz >> 1
    return xs << (2 * k), k, np.zeros_like(xs)


def short_sqrt(m, prm):
    """s ≈ √m / 2^(11 - s_bits)，以及 r = m − (s·2^(11-s_bits))²。全部整數。"""
    shift = 11 - prm.s_bits  # a = s·2^shift
    if prm.s_mode == "floor":
        s = np.array([math.isqrt(int(v)) for v in (m >> (2 * shift))], dtype=np.int64)
    else:
        # t = floor(2√(m / 4^shift))，再取 round 或最近的奇數
        t = np.array([math.isqrt(int(v)) for v in (m >> (2 * shift - 2))], dtype=np.int64)
        if prm.s_mode == "round":
            s = (t + 1) >> 1
        elif prm.s_mode == "odd":
            # 最近的奇數 = 2·floor(√M / 2) + 1，使 |√M − s| ≤ 1
            s = 2 * ((t >> 1) >> 1) + 1
        else:
            raise ValueError(prm.s_mode)
    s = np.clip(s, prm.clamp_lo, prm.clamp_hi)
    a2 = (s * s) << (2 * shift)
    return s, m - a2, shift


def floor_div(num, den):
    """整數 floor 除法（numpy 的 // 對負數本來就是 floor）。"""
    return num // den


def compute_u(r, s, shift, prm):
    """u = r / (s·2^shift)²，回傳 (u_int, 小數位數)。twodiv 模擬兩次長除法各自 floor。"""
    U = prm.u_bits
    if prm.u_mode == "float":
        return None, None
    if prm.u_mode == "exact":
        return floor_div(r << (U - 2 * shift), s * s), None
    # 第一次：q1 = floor(r·2^A / s)，A = u_split；第二次：floor(q1·2^B / s)
    A = prm.u_split
    B = U - 2 * shift - A
    if B < 0:
        raise OverflowError("u_split 太大")
    q1 = floor_div(r << A, s)
    return floor_div(q1 << B, s), q1


def poly_coeffs(lo, hi, degree, fit):
    """(1+u)^(-1/2) 在 [lo, hi] 上的多項式係數（由低到高次）。"""
    if fit == "taylor":
        return [math.comb(2 * j, j) * (-0.25) ** j for j in range(degree + 1)]
    n = 64
    nodes = np.cos((2 * np.arange(n) + 1) * np.pi / (2 * n))
    us = (lo + hi) / 2 + (hi - lo) / 2 * nodes
    if fit == "half":
        # c1 = −1/2（乘 u 只是移位），其餘係數用最小平方擬合 g(u) + u/2
        cols = [us**j for j in range(degree + 1) if j != 1]
        sol = np.linalg.lstsq(np.stack(cols, axis=1), (1 + us) ** -0.5 + us / 2, rcond=None)[0]
        coefs = list(sol)
        coefs.insert(1, -0.5)
        return coefs
    cheb = np.polynomial.chebyshev.Chebyshev.fit(us, (1 + us) ** -0.5, degree, domain=[lo, hi])
    return list(cheb.convert(kind=np.polynomial.Polynomial).coef)


def horner(u_int, U, coefs, prm):
    """N = Σ c_j u^j，回傳 (N_int, 小數位數)。每個乘積 floor 到 W 位，係數四捨五入到 Bc 位。"""
    W, Bc = prm.w_bits, prm.coef_bits
    # 係數換成 W 位的整數（Bc < W 時先四捨五入到 Bc 位再左移）
    cq = [round(c * 2**Bc) << (W - Bc) for c in coefs]
    h = np.full(u_int.shape, cq[-1], dtype=np.int64)
    for c in reversed(cq[:-1]):
        # h·u：h 有 W 位小數、u 有 U 位小數 → floor 回 W 位
        prod = h * u_int  # 可能很大，檢查溢位
        if np.abs(prod).max() >= 2**62:
            raise OverflowError("Horner 乘積超過 int64，請減少 W 或 U")
        h = c + floor_div(prod, 1 << U)
    return h, W


def poly_terms(u_int, U, coefs, prm):
    """N = c0 + T(c1·u) + T(c2·u_hi²) + T(c3·u_hi³)：每一項各自 floor 到 W 位。

    u² 只用 u 的前 u2_bits 個小數位、u³ 只用前 u3_bits 個（電路只需要算這麼寬的平方與立方）。
    """
    W, Bc = prm.w_bits, prm.coef_bits
    cq = [round(c * 2**Bc) for c in coefs]

    def term(c, v, frac):
        """floor(c·v / 2^(frac + Bc − W))：c 有 Bc 位小數、v 有 frac 位小數 → W 位小數。"""
        d = frac + Bc - W
        if abs(c) * float(np.abs(v).max()) * 2.0 ** max(0, -d) >= 2.0**62:
            # 會超過 int64：改用 Python 整數（object 陣列，慢一點但精確）
            prod = v.astype(object) * c
            out = prod // (1 << d) if d >= 0 else prod * (1 << -d)
            return out.astype(np.int64)
        return floor_div(c * v, 1 << d) if d >= 0 else (c * v) << -d

    if max(prm.u2_bits, prm.u3_bits) > U:
        raise OverflowError("u2_bits／u3_bits 不能大於 u_bits")
    N = term(cq[0], np.ones_like(u_int), 0)
    N = N + term(cq[1], u_int, U)
    if len(cq) > 2:
        uh = u_int >> (U - prm.u2_bits)
        N = N + term(cq[2], uh * uh, 2 * prm.u2_bits)
    if len(cq) > 3:
        uh = u_int >> (U - prm.u3_bits)
        N = N + term(cq[3], uh * uh * uh, 3 * prm.u3_bits)
    return N, W


def phase_units(N, W, k, s, shift, prm):
    """φ = 2^k·N / (s·2^shift)，對齊到絕對位元 2^-out_bits，回傳整數（單位 2^-B 圈）。"""
    B = prm.out_bits
    e = k + B - W - shift  # φ·2^B = N·2^e / s
    num = np.where(e >= 0, N << np.maximum(e, 0), N)
    den = np.where(e >= 0, s, s << np.maximum(-e, 0))
    if prm.out_mode == "round":
        num = 2 * num + den
        den = 2 * den
    return floor_div(num, den)


def run_model(prm, xs, target, tol, want_parts=False):
    """整條管線；回傳 dict（誤差統計），want_parts 時順便回傳中間值。"""
    m, k, p = normalize(xs, prm.norm)
    s, r, shift = short_sqrt(m, prm)
    a = (s << shift).astype(np.float64)
    u_true = r / a**2
    lo, hi = float(u_true.min()), float(u_true.max())
    base = poly_coeffs(lo, hi, prm.degree, prm.fit)
    N_parts = []
    U = prm.u_bits
    if prm.u_mode == "float":
        # 不量化 u 與乘積：只看多項式本身的誤差（用 float64，相對誤差約 1e-16）
        poly = np.polyval(base[::-1], u_true)
        phi = np.ldexp(np.where(p == 1, math.sqrt(2), 1.0) * poly / a, k)
        err_turns = phi - 1 / np.sqrt(xs.astype(np.float64))
        err = np.round(err_turns * 2.0**64).astype(np.int64)
    else:
        u_int, q1 = compute_u(r, s, shift, prm)
        poly = poly_terms if prm.poly_mode == "terms" else horner
        for cp in (1.0, math.sqrt(2)):
            N, W = poly(u_int, U, [cp * c for c in base], prm)
            N_parts.append(N)
        N = np.where(p == 1, N_parts[1], N_parts[0])
        phi_int = phase_units(N, prm.w_bits, k, s, shift, prm)
        units = (phi_int.astype(np.uint64) << np.uint64(64 - prm.out_bits))
        err = (units - target).view(np.int64)
    used = np.abs(err).astype(np.float64)
    ratio = used / tol.astype(np.float64)
    margin = tol.astype(np.float64) - used
    worst = int(np.argmax(ratio))
    out = {
        "max_ratio": float(ratio.max()),
        "worst_x": int(xs[worst]),
        "min_margin": float(margin.min()),  # 單位 2^-64 圈
        "margin_x": int(xs[int(np.argmin(margin))]),
        "u_range": (lo, hi),
        "s_range": (int(s.min()), int(s.max())),
        "r_range": (int(r.min()), int(r.max())),
        "coefs": base,
    }
    if want_parts:
        out.update(m=m, k=k, p=p, s=s, r=r, err=err)
        if prm.u_mode != "float":
            out.update(u_int=u_int, N=N, q1=q1)
    return out


def rotation_cost(min_margin_units, n_rot=33):
    """官方算法：eps = π·min_margin / 2^64 / n_rot；回傳 (eps, 每個 rotation 的 T, 全部 Toffoli-eq)。"""
    if min_margin_units <= 0:
        return None, math.inf, math.inf
    eps = math.pi * min_margin_units / 2**64 / n_rot
    t = 0.56 * math.log2(1 / eps) + 5.3
    return eps, t, n_rot * t / 4


def bits_signed(lo, hi):
    """裝得下 [lo, hi] 的二補數位元數。"""
    need = max(abs(lo), abs(hi) + 1)
    return int(math.ceil(math.log2(need))) + 1


def describe(prm, res):
    eps, t, toff = rotation_cost(res["min_margin"])
    print(f"  max |誤差|/tol = {res['max_ratio']:.4f}（x = {res['worst_x']}），"
          f"min_margin = {res['min_margin'] / 2**64:.4e} 圈（x = {res['margin_x']}）")
    if eps:
        print(f"  33 個 rotation：eps = {eps:.3e}，每個 {t:.2f} T，合計 {toff:.1f} Toffoli-eq")
    else:
        print("  不過關（有 x 超出容許）")


# ---------------------------------------------------------------- 指令


def cmd_report(args):
    target, tol = reference()
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    prm = params_from(args)
    print(f"參數：{prm}")
    res = run_model(prm, xs, target, tol, want_parts=True)
    lo, hi = res["u_range"]
    print(f"  s ∈ [{res['s_range'][0]}, {res['s_range'][1]}]，r ∈ [{res['r_range'][0]}, {res['r_range'][1]}]"
          f"（{bits_signed(*res['r_range'])} bit 二補數），u ∈ [{lo:.6f}, {hi:.6f}]"
          f" = [−2^{math.log2(-lo):.2f}, 2^{math.log2(hi):.2f}]")
    print("  係數：" + ", ".join(f"{c:+.10f}" for c in res["coefs"]))
    describe(prm, res)
    if "u_int" in res:
        u = res["u_int"]
        print(f"  暫存器寬度：u {bits_signed(int(u.min()), int(u.max()))} bit（含號），"
              f"N {int(res['N'].max()).bit_length()} bit，k {int(res['k'].max()).bit_length()} bit，"
              f"p {int(res['p'].max())} bit")
        print(f"  寬度（給成本模型）：{widths(res, prm)}")
        # 除法的輪數：φ 對齊到 2^-B，k=0 時 φ ≈ 2^-10.5..2^-11 → 有效商位數
        print(f"  最後一次除法的商（對齊 2^-{prm.out_bits}）：k=0 約 {prm.out_bits - 10} 個非零位，"
              f"k 平移最多再加 {int(res['k'].max())} 輪")

    # 誤差來源拆解：把某一步換成精確，看 max ratio 怎麼變
    print()
    print("誤差來源拆解（其他步驟照目前參數）：")
    for label, change in (
        ("只有多項式近似（u、係數、乘積都不量化，float64）", dict(u_mode="float")),
        ("u 一次 floor（不是兩次除法）", dict(u_mode="exact")),
        ("係數與乘積各多 6 位", dict(coef_bits=prm.coef_bits + 6, w_bits=prm.w_bits + 6)),
        ("u 多 6 位", dict(u_bits=prm.u_bits + 6)),
        ("輸出 floor（不四捨五入）", dict(out_mode="floor")),
    ):
        alt = dataclasses.replace(prm, **change)
        try:
            r2 = run_model(alt, xs, target, tol)
            print(f"  {label:44}  max ratio {r2['max_ratio']:.4f}  min_margin {r2['min_margin'] / 2**64:+.3e}")
        except OverflowError as ex:
            print(f"  {label:44}  {ex}")


SEARCH_KNOBS = ("u_bits", "u_split", "w_bits", "coef_bits", "u2_bits", "u3_bits")


def widths(res, prm):
    """各暫存器需要的寬度（bit），給成本模型用。"""
    out = {"r": bits_signed(*res["r_range"])}
    if res.get("u_int") is not None:
        u = res["u_int"]
        out["u"] = bits_signed(int(u.min()), int(u.max()))
        out["N"] = int(res["N"].max()).bit_length()
    if res.get("q1") is not None:
        q1 = res["q1"]
        out["q1"] = bits_signed(int(q1.min()), int(q1.max()))
    return out


def cmd_search(args):
    """逐一把每個位寬降到「剛好還過關」，其他位寬維持寬鬆；最後合起來確認，不過就逐一加 1。"""
    target, tol = reference()
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    base = params_from(args)
    loose = dataclasses.replace(base, u_bits=32, u_split=16, w_bits=32, coef_bits=32,
                                u2_bits=26, u3_bits=22)
    print(f"基本參數：{base}")
    print(f"門檻：max |誤差|/tol ≤ {args.limit}（其餘留給 rotation 的合成誤差）")

    def ok(prm):
        try:
            res = run_model(prm, xs, target, tol)
        except OverflowError:
            return False, None
        return res["max_ratio"] <= args.limit, res

    good, res = ok(loose)
    print(f"  寬鬆位寬：max ratio {res['max_ratio']:.4f}")
    if not good:
        print("寬鬆位寬也不過關：多項式或 s 的設定本身不夠準")
        return
    best = {}
    for knob in SEARCH_KNOBS:
        lo = 1
        hi = getattr(loose, knob)
        while lo < hi:  # 二分搜尋最小可過關的值
            mid = (lo + hi) // 2
            if ok(dataclasses.replace(loose, **{knob: mid}))[0]:
                hi = mid
            else:
                lo = mid + 1
        best[knob] = lo
        print(f"  {knob:10} 最小 {lo}", flush=True)
    prm = dataclasses.replace(loose, **best)
    while True:
        good, res = ok(prm)
        if good:
            break
        # 合起來不過：把對誤差最敏感的位寬加 1（依序試，挑 max ratio 降最多的）
        trials = []
        for knob in SEARCH_KNOBS:
            t = dataclasses.replace(prm, **{knob: getattr(prm, knob) + 1})
            r = ok(t)[1]
            trials.append((r["max_ratio"] if r else math.inf, knob, t))
        trials.sort(key=lambda t: t[0])
        prm = trials[0][2]
        print(f"  合起來不過，{trials[0][1]} +1")
    print()
    print(f"最小位寬：{ {k: getattr(prm, k) for k in SEARCH_KNOBS} }")
    res = run_model(prm, xs, target, tol, want_parts=True)
    describe(prm, res)
    print(f"  暫存器寬度：{widths(res, prm)}")


def params_from(args):
    prm = Params()
    for f in dataclasses.fields(Params):
        v = getattr(args, f.name, None)
        if v is not None:
            setattr(prm, f.name, v)
    if prm.norm == 2 and args.clamp_lo is None:
        prm.clamp_lo = 64
    return prm


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("report", "search"))
    for f in dataclasses.fields(Params):
        typ = type(f.default) if f.default is not None else int
        parser.add_argument("--" + f.name.replace("_", "-"), dest=f.name, type=typ, default=None)
    parser.add_argument("--limit", type=float, default=0.9, help="search 的門檻（預設 0.9）")
    args = parser.parse_args()
    {"report": cmd_report, "search": cmd_search}[args.command](args)


if __name__ == "__main__":
    main()
