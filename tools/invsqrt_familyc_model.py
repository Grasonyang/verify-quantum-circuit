"""invsqrt family C（19ac00a3 的架構）的位元精確模型與除數寬度 w 的成本估計（issue #38）。

19ac00a3 的資料流（正向；每 shot Toffoli 來自 tools/invsqrt_mirror_compare.py rounds）：
  正規化   0–875       46    m = x·4^k ∈ [2^20, 2^22)
  開根號   876–2066    65    s = isqrt(m)（11 bit）與帶號餘數 c1（#31，全部 x 驗證）
  除法一   2067–3893   129   開根號往小數位繼續做（逐位遞迴，15 輪，寬 10→13 再截斷縮小）。
                             3894 之前 ~(q0..q13) = (√m − 4D)·2^12，全部 x 的差在 [−1.04, +0.08]
                             （probe 驗證），D = s >> 2 是 s 的前 9 位（含最高位）
  除法二   3894–5630   122   u = e/(4D)：以 9-bit 的 D（q15–q21、q26）當除數，17 輪
                             （12 輪 × 8 + 截斷尾 7,6,5,4,2）；5618 的 ~(q14..q0,q31,q25) 在約一半的 x
                             上等於 u 的 2^-9..2^-25 位（±1），其餘 x 的編碼沒有解開
  二階項   5631–6420   53    u 的平方（不碰 D 的 qubit）
  主除法   6421–9195   202   26 輪；15 輪滿寬，每輪一次 9-bit 加減（8.00 Toffoli）。6967 之後除數的
                             qubit 是 s[3..9] = q15–q21（全部 x 驗證），s[2] 在第一輪併入
  平移     9196–10576  28.5  依 k 對齊（CSWAP）。9196 之前 y = 2^33/√m − 2^22 在 q1–q14、q26、q23、
                             q30、q35、q34、q22、q27、q21（低到高），全部 x 的差在 [−1.40, +0.35]
所以「除數寬度」w（含最高位）在 19ac00a3 已經是 9，不是 11：兩次除法都不用完整的 11-bit s。

模型（全部 3,133,452 個 x，整數運算；N 的組法是簡化，電路實際的 N 沒有完全解開）：
  D = s >> (11 − w)，A = D·2^(11−w) ≈ √m
  E = floor(√m·2^F) − A·2^F                     （除法一的輸出，F 個小數位）
  U = floor(E·2^Ub / (A·2^F))                   （除法二，u 到 2^-Ub）
  N = 2^W − U·2^(W−Ub) + floor(c2·u_h²) [− floor(u_c³)]   （u_h 只用 u 的前 Hf 個小數位）
  φ = 2^k·N/A，對齊 2^-36 四捨五入              （主除法 + 平移）
回報 max |誤差|/tol、min_margin、rotation 成本，各暫存器寬度與輪數。

子指令：
  report  --w 9 [--F 15 --Ub 25 --Hf 18 --W 27 --deg 2]   一組參數的誤差與寬度
  search  --w 8 --deg 3                                    逐一把位寬降到剛好過關（門檻 --limit）
  cost    [--ws 8,9,10]                                    每個 w 搜尋最小位寬，估 ΔToffoli、ΔC、峰值 qubit 變化
  probe   電路.kmb 指令 qubit,... 參照 [--invert]          全部 x 模擬到該指令，把 qubit 讀成整數和參照值比較
          參照：e:F（(√m−4D)·2^F）、u:B（e/(4D)·2^B）、y:B（2^B/√m）、D（s>>2）

用法：
  .venv/bin/python tools/invsqrt_familyc_model.py report --w 9
  .venv/bin/python tools/invsqrt_familyc_model.py cost
  .venv/bin/python tools/invsqrt_familyc_model.py probe 電路.kmb 3894 0,1,2,3,4,5,6,7,8,9,10,11,12,13 e:12 --invert

記憶體：模型每個 x 幾個 int64（< 1 GiB）；probe 每批 65536 個 x（< 1 GiB）。時間：report 幾秒、cost 約 10 分鐘、probe 幾秒。
"""

import argparse
import dataclasses
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import invsqrt_plan1_model as plan1  # noqa: E402

OUT_BITS = 36

# 19ac00a3 的實測（每 shot Toffoli；tools/invsqrt_mirror_compare.py rounds 2067:11620 的逐輪結果）
REF_W = 9
REF_C = 1670.216
REF_Q = 36
REF_STAGE = {
    "除法一（e 到 2^-14）": 129.0,
    "除法二（u = e/4D）": 122.0,
    "二階項（u² 視窗 10 bit）": 53.0,
    "主除法（26 輪）": 202.0,
}
# 反算對正向的倍率：核心（二階項＋主除法＋平移）反算 292.0 對正向 283.5；除法一二反算 327.05 對 251
UNCOMP_CORE = 291.88 / 283.5
UNCOMP_DIV = 327.05 / 251.0


# ---------------------------------------------------------------- 參數與模型


@dataclasses.dataclass
class Params:
    w: int = 9  # 除數 D 的位數（含最高位）
    F: int = 15  # e 的有效小數位數（除法一的精度；15 讓模型的 min_margin 對上 19ac00a3，見 cost 的校準）
    Ub: int = 25  # u 的小數位數（除法二算到 2^-Ub）
    Hf: int = 18  # 平方只用 u 的前 Hf 個小數位
    W: int = 27  # N 的小數位數
    c2: float = 1 - 2**-8  # 二次係數（1 − 2^-8 吸收大部分 −u³）
    Bc: int = 12  # c2 的小數位數
    deg: int = 2
    Cf: int = 12  # 三次項只用 u 的前 Cf 個小數位
    Uround: int = 0  # 1：u 四捨五入；0：floor
    Eround: int = 0  # 1：e 四捨五入到 2^-F；0：floor


def isqrt_array(v):
    """整數平方根（int64 陣列，v < 2^62）。"""
    r = np.floor(np.sqrt(v.astype(np.float64))).astype(np.int64)
    for _ in range(2):
        r = r - (r * r > v)
        r = r + ((r + 1) * (r + 1) <= v)
    return r


def best_c2(w):
    """二次係數：讓 (1 − u + c2·u²)·√m/A − 1 的最大相對誤差最小（float，不量化）。"""
    xs = np.arange(1, plan1.MAX_X + 1, dtype=np.int64)
    m, _, _ = plan1.normalize(xs, 2)
    sq = np.sqrt(m.astype(np.float64))
    s = isqrt_array(m)
    A = ((s >> (11 - w)) << (11 - w)).astype(np.float64)
    u = sq / A - 1
    best = None
    for c2 in np.linspace(0.97, 1.0, 301):
        r = np.abs((1 - u + c2 * u * u) * sq / A - 1).max()
        if best is None or r < best[0]:
            best = (r, c2)
    return best[1]


def run(prm, xs, target, tol, want=False):
    m, k, _ = plan1.normalize(xs, 2)
    s = isqrt_array(m)
    shift = 11 - prm.w
    D = s >> shift
    A = D << shift
    if prm.Eround:
        # round(√m·2^F) = floor(√(m·4^(F+1)) / 2 + 1/2)
        E = ((isqrt_array(m << (2 * prm.F + 2)) + 1) >> 1) - (A << prm.F)
    else:
        E = isqrt_array(m << (2 * prm.F)) - (A << prm.F)
    a = prm.Ub - prm.F - shift
    if a < 0:
        raise OverflowError("Ub 太小")
    U = (2 * (E << a) + D) // (2 * D) if prm.Uround else (E << a) // D
    Hf = min(prm.Hf, prm.Ub)
    uh = U >> (prm.Ub - Hf)
    c2q = round(prm.c2 * 2**prm.Bc)
    d2 = 2 * Hf + prm.Bc - prm.W
    sq = uh * uh * c2q
    term2 = sq >> d2 if d2 >= 0 else sq << -d2
    N = (1 << prm.W) - (U << (prm.W - prm.Ub) if prm.W >= prm.Ub else U >> (prm.Ub - prm.W)) + term2
    if prm.deg >= 3:
        Cf = min(prm.Cf, prm.Ub)
        uc = U >> (prm.Ub - Cf)
        d3 = 3 * Cf - prm.W
        cube = uc * uc * uc
        N = N - (cube >> d3 if d3 >= 0 else cube << -d3)
    p = plan1.Params(out_bits=OUT_BITS, out_mode="round")
    tolf = tol.astype(np.float64)

    def signed_ratio(bias):
        phi = plan1.phase_units(N + bias, prm.W, k, D, shift, p)
        units = phi.astype(np.uint64) << np.uint64(64 - OUT_BITS)
        return (units - target).view(np.int64)

    # N 加一個常數（電路裡是免費的）讓誤差置中：N 的 1 個 LSB 約是 2^(24−W) 個 tol
    bias = 0
    for _ in range(3):
        rel = signed_ratio(bias) / tolf
        step = -int(round((rel.max() + rel.min()) / 2 / 2.0 ** (24 - prm.W)))
        if step == 0:
            break
        bias += step
    err = signed_ratio(bias)
    used = np.abs(err).astype(np.float64)
    ratio = used / tol.astype(np.float64)
    margin = tol.astype(np.float64) - used
    out = {"max_ratio": float(ratio.max()), "worst_x": int(xs[int(np.argmax(ratio))]),
           "min_margin": float(margin.min()), "bias": bias}
    if want:
        out.update(E=E, U=U, uh=uh, N=N, D=D)
    return out


def widths(prm, res):
    """各暫存器的寬度與各段輪數。"""
    E, U = res["E"], res["U"]
    n_u = int(U.max()).bit_length()  # u 的有效位數（u < 2^-(w-1)）
    return {
        "D（變動位）": prm.w - 1,
        "e": int(E.max()).bit_length(),
        "u 有效位（除法二輪數）": n_u,
        "u² 視窗": max(0, min(prm.Hf, prm.Ub) - (prm.Ub - n_u)),
        "u³ 視窗": max(0, min(prm.Cf, prm.Ub) - (prm.Ub - n_u)) if prm.deg >= 3 else 0,
        "e 有效小數位": prm.F,
        "N 小數位": prm.W,
    }


# ---------------------------------------------------------------- 成本（用 19ac00a3 的實測單價）


def stage_cost(prm, wd):
    """每個方向的各段 Toffoli（只算會隨 w、位寬改變的段）。"""
    w = prm.w
    n_u = wd["u 有效位（除法二輪數）"]
    n_h = wd["u² 視窗"]
    out = {}
    # 除法一：e 的精度由輸出精度決定、與 w 無關（e + D 的總寬固定 11 + F），照 19ac00a3 的 129
    out["除法一（e 到 2^-14）"] = 129.0
    # 除法二：第一輪 2，滿寬 (n_u − 5) 輪 × (w − 1)，截斷尾 4 輪 (w−2)…(w−5) 加最後一輪 2
    out["除法二（u = e/4D）"] = 2 + (n_u - 5) * (w - 1) + (4 * w - 14) + 2
    # 二階項：n_h-bit 平方 ≈ n_h(n_h − 1)/2 + 0.8·n_h（n_h = 10 時 53）
    out["二階項（u² 視窗 10 bit）"] = n_h * (n_h - 1) / 2 + 0.8 * n_h
    if prm.deg >= 3:
        n_c = wd["u³ 視窗"]
        # u_c² 再乘 u_c：一次 n_c 平方 + 一次 n_c×n_c 截斷乘法 + 加回 N
        out["三階項"] = n_c * (n_c - 1) / 2 + n_c * n_c / 2 + 2 * n_c
    # 主除法：26 輪（由輸出精度決定，與 w 無關）：前 4 輪共 45、每輪隨 w ±1；15 輪滿寬 × (w−1)；
    # 尾 7 輪是截斷的（共 37），當作不變
    out["主除法（26 輪）"] = 45 + 4 * (w - REF_W) + 15 * (w - 1) + 37
    return out


def rotation_eq(min_margin):
    return plan1.rotation_cost(min_margin, 33)[2]


def qubit_delta(prm, wd, ref_wd):
    """峰值區的 qubit 變化（相對 19ac00a3 的 36）的下界：只算資料暫存器的寬度差，不含新多出的 ancilla。

    19ac00a3 這四區都有 36 全滿的指令（tools/invsqrt_profile.py 的 rank），所以任何一區 +1 就是 Q = 37。
    """
    dw = prm.w - REF_W
    du = wd["u 有效位（除法二輪數）"] - ref_wd["u 有效位（除法二輪數）"]
    dh = wd["u² 視窗"] - ref_wd["u² 視窗"]
    out = {
        # 主除法尾端／相位：y、D、k 加 2 個暫存（9196 實測 22 + 8 + 4 + 2 = 36）；D 少一位就少一個
        "主除法尾端＋相位（y + D + k）": dw,
        # MBU 反算迴圈：餘數 (w+1) + D (w−1)
        "MBU 反算迴圈（餘數 + D）": 2 * dw,
        # 二階項：D、u、平方視窗各自的寬度差；三階項至少要多存 u_c² 的前 n_c 位
        "二階項（D + u + u² 暫存）": dw + du + dh + (wd["u³ 視窗"] if prm.deg >= 3 else 0),
        # 除法二與其反算：e + D 總寬固定（11 + F），餘數 (w+1) 與商位 (u) 一增一減
        "除法二／反算（e + D + 餘數 + u）": dw + du,
    }
    return out


# ---------------------------------------------------------------- 指令


def reference_arrays():
    target, tol = plan1.reference()
    xs = np.arange(1, plan1.MAX_X + 1, dtype=np.int64)
    return xs, target, tol


def describe(prm, res):
    eps, t, eq = plan1.rotation_cost(res["min_margin"], 33)
    print(f"  max |誤差|/tol = {res['max_ratio']:.4f}（x = {res['worst_x']}），"
          f"min_margin = {res['min_margin'] / 2**64:.3e} 圈")
    if eps:
        print(f"  33 個 rotation：每個 {t:.2f} T，合計 {eq:.1f} Toffoli-eq")
    else:
        print("  不過關")


def cmd_report(args):
    xs, target, tol = reference_arrays()
    prm = params_from(args)
    res = run(prm, xs, target, tol, want=True)
    print(f"參數：{prm}")
    describe(prm, res)
    print(f"  寬度：{widths(prm, res)}")


KNOBS = ("F", "Ub", "Hf", "W", "Bc", "Cf")


LOOSE = {"F": 17, "Ub": 30, "Hf": 26, "W": 32, "Bc": 14, "Cf": 20}  # 再寬會超過 int64


def search(base, xs, target, tol, limit, knobs=KNOBS, verbose=True):
    """把 knobs 裡的位寬逐一二分降到剛好 max |誤差|/tol ≤ limit；其他參數照 base。"""
    knobs = [k for k in knobs if k != "Cf" or base.deg >= 3]
    loose = dataclasses.replace(base, **{k: LOOSE[k] for k in knobs})

    def ok(prm):
        try:
            res = run(prm, xs, target, tol)
        except OverflowError:
            return False, None
        return res["max_ratio"] <= limit, res

    good, res = ok(loose)
    if not good:
        if verbose:
            print(f"  寬鬆位寬也不過關（max ratio {res['max_ratio'] if res else float('nan'):.3f}）")
        return None
    best = {}
    for knob in knobs:
        lo, hi = 1, getattr(loose, knob)
        while lo < hi:
            mid = (lo + hi) // 2
            if ok(dataclasses.replace(loose, **{knob: mid}))[0]:
                hi = mid
            else:
                lo = mid + 1
        best[knob] = lo
    prm = dataclasses.replace(loose, **best)
    for _ in range(40):  # 合起來不過：每次把最有效的一個位寬加 1
        if ok(prm)[0]:
            break
        trials = []
        for knob in knobs:
            t = dataclasses.replace(prm, **{knob: getattr(prm, knob) + 1})
            r = ok(t)[1]
            trials.append((r["max_ratio"] if r else math.inf, knob, t))
        trials.sort(key=lambda v: v[0])
        prm = trials[0][2]
    else:
        return None
    if verbose:
        print(f"  最小位寬：{ {k: getattr(prm, k) for k in knobs} }")
    return prm


def cmd_search(args):
    xs, target, tol = reference_arrays()
    base = params_from(args)
    if args.c2 is None:
        base.c2 = best_c2(base.w)
    print(f"基本參數：{base}；門檻 max |誤差|/tol ≤ {args.limit}")
    prm = search(base, xs, target, tol, args.limit)
    if prm:
        res = run(prm, xs, target, tol, want=True)
        describe(prm, res)
        print(f"  寬度：{widths(prm, res)}")


def cmd_cost(args):
    xs, target, tol = reference_arrays()
    # 19ac00a3 的位寬（實測：F 14、u 到 2^-25、u² 視窗 10）做校準點
    ref = Params()  # 19ac00a3：w 9、u 到 2^-25（17 輪）、u² 視窗 10、F 15（校準 min_margin）
    ref_res = run(ref, xs, target, tol, want=True)
    # 比較的門檻：模型裡 19ac00a3 位寬的 max |誤差|/tol（電路還有角度擬合吸收系統誤差，絕對值不準，只比相對）
    limit = args.limit if args.limit else ref_res["max_ratio"]
    ref_wd = widths(ref, ref_res)
    ref_cost = stage_cost(ref, ref_wd)
    ref_rot = rotation_eq(ref_res["min_margin"])
    print("== 校準：19ac00a3 的位寬放進模型 ==")
    describe(ref, ref_res)
    print(f"  寬度：{ref_wd}")
    for name, v in ref_cost.items():
        print(f"  {name:24} 模型 {v:6.1f}  實測 {REF_STAGE.get(name, float('nan')):6.1f}")
    print()
    rows = []
    for w in [int(v) for v in args.ws.split(",")]:
        for deg in (2, 3):
            # e、N 的絕對精度（F、W）與輸出精度有關、與 w 無關，固定成校準點的值；
            # 搜尋 u 的精度、u² 視窗、u³ 視窗，門檻是模型裡 19ac00a3 位寬的 max |誤差|/tol
            base = dataclasses.replace(ref, w=w, deg=deg, c2=best_c2(w) if deg == 2 else 1.0)
            print(f"== w = {w}，{'二' if deg == 2 else '三'}階（c2 = {base.c2:.4f}，F {base.F}、W {base.W} 固定，"
                  f"門檻 {limit:.4f}）==")
            prm = search(base, xs, target, tol, limit, knobs=("Ub", "Hf", "Cf"))
            if prm is None:
                rows.append((w, deg, None))
                print()
                continue
            res = run(prm, xs, target, tol, want=True)
            wd = widths(prm, res)
            describe(prm, res)
            print(f"  寬度：{wd}")
            cost = stage_cost(prm, wd)
            d_fwd_div = sum(cost[k] - ref_cost[k] for k in ("除法一（e 到 2^-14）", "除法二（u = e/4D）"))
            d_fwd_core = sum(cost.get(k, 0) - ref_cost.get(k, 0)
                             for k in ("二階項（u² 視窗 10 bit）", "三階項", "主除法（26 輪）"))
            d_tof = d_fwd_div * (1 + UNCOMP_DIV) + d_fwd_core * (1 + UNCOMP_CORE)
            d_rot = rotation_eq(res["min_margin"]) - ref_rot
            dq = qubit_delta(prm, wd, ref_wd)
            q = REF_Q + max(0, max(dq.values()))
            for name, v in cost.items():
                print(f"  {name:24} {v:6.1f}（Δ {v - ref_cost.get(name, 0):+6.1f}／方向）")
            print(f"  ΔToffoli/shot（正向 + 反算）{d_tof:+.1f}，Δrotation {d_rot:+.1f} → ΔC {d_tof + d_rot:+.1f}")
            print(f"  峰值 qubit 變化（下界）：{dq} → Q ≥ {q}")
            C = REF_C + d_tof + d_rot
            print(f"  cost ≥ {q} × {C:.1f} = {q * C:,.0f}（19ac00a3：60,127.77）")
            rows.append((w, deg, (d_tof + d_rot, q, q * C)))
            print()
    print("== 摘要（判死：Q > 36 或 ΔC > −30）==")
    for w, deg, r in rows:
        if r is None:
            print(f"  w={w} {deg} 階：數值不過關")
        else:
            dc, q, cost = r
            verdict = "kill" if (q > 36 or dc > -30) else "go"
            print(f"  w={w} {deg} 階：ΔC {dc:+7.1f}，Q ≥ {q}，cost ≥ {cost:,.0f} → {verdict}")


# ---------------------------------------------------------------- probe：對全部 x 讀暫存器


def reference_value(name, x):
    """參照值（float，或整數 D）。"""
    from invsqrt_span_trace import normalize  # 延遲載入（需要 kickmix）
    k, m = normalize(x)
    s = math.isqrt(m)
    D = s >> 2
    kind, _, bits = name.partition(":")
    if kind == "D":
        return D
    e = math.sqrt(m) - 4 * D
    if kind == "e":
        return e * 2 ** int(bits)
    if kind == "u":
        return e / (4 * D) * 2 ** int(bits)
    if kind == "y":
        return 2 ** int(bits) / math.sqrt(m)
    raise ValueError(name)


def cmd_probe(args):
    import kickmix as km
    from invsqrt_profile import MAX_X, load_lines
    from invsqrt_span_trace import start_simulator

    circuit, lines = load_lines(args.circuit)
    point = int(args.point)
    qubits = [int(v) for v in args.qubits.split(",")]  # 由低位到高位
    prefix = km.Circuit("\n".join(lines[:point]))
    reg = km.array([km.q(q) for q in qubits])
    lo, hi, n_bad, worst = math.inf, -math.inf, 0, []
    xs_all = np.arange(args.xmin, MAX_X + 1, dtype=np.uint64)
    for begin in range(0, len(xs_all), args.batch):
        batch = xs_all[begin:begin + args.batch]
        sim = start_simulator(batch, args.seed + begin)
        sim.do(prefix)
        bits = sim.read_across_shots(reg)  # (qubit, shot)
        if args.invert:
            bits = ~bits
        val = (bits.astype(np.int64) << np.arange(len(qubits), dtype=np.int64)[:, None]).sum(axis=0)
        ref = np.array([reference_value(args.ref, int(x)) for x in batch], dtype=np.float64) - args.offset
        d = val - ref
        lo, hi = min(lo, float(d.min())), max(hi, float(d.max()))
        bad = np.flatnonzero(np.abs(d) > args.tol)
        n_bad += len(bad)
        worst = (worst + [(int(batch[i]), float(d[i])) for i in bad[:3]])[:5]
    offset = f" − {args.offset:g}" if args.offset else ""
    print(f"指令 {point} 之前，qubit {qubits}（{'反相' if args.invert else '原樣'}）讀成整數，"
          f"減去 {args.ref}{offset}：x = {args.xmin}..{MAX_X} 的差值範圍 [{lo:+.4f}, {hi:+.4f}]")
    print(f"  |差| > {args.tol} 的 x：{n_bad} 個" + (f"，例如 {worst}" if worst else ""))
    return 0


# ---------------------------------------------------------------- 主程式


def params_from(args):
    prm = Params()
    for f in dataclasses.fields(Params):
        v = getattr(args, f.name, None)
        if v is not None:
            setattr(prm, f.name, v)
    return prm


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("report", "search"):
        p = sub.add_parser(name)
        for f in dataclasses.fields(Params):
            p.add_argument("--" + f.name, dest=f.name, type=type(f.default), default=None)
        p.add_argument("--limit", type=float, default=0.9)
    p = sub.add_parser("cost")
    p.add_argument("--ws", default="8,9,10")
    p.add_argument("--limit", type=float, default=None, help="預設用模型裡 19ac00a3 位寬的 max ratio")
    p = sub.add_parser("probe")
    p.add_argument("circuit")
    p.add_argument("point")
    p.add_argument("qubits", help="逗號分隔，由低位到高位")
    p.add_argument("ref", help="e:F、u:B、y:B 或 D")
    p.add_argument("--invert", action="store_true")
    p.add_argument("--offset", type=float, default=0.0, help="參照值先減掉這個常數（例如 y 的最高位不存）")
    p.add_argument("--tol", type=float, default=1.5, help="差值超過這個就列出（預設 1.5 LSB）")
    p.add_argument("--xmin", type=int, default=4)
    p.add_argument("--batch", type=int, default=65536)
    p.add_argument("--seed", type=int, default=5)
    args = parser.parse_args()
    return {"report": cmd_report, "search": cmd_search, "cost": cmd_cost, "probe": cmd_probe}[args.command](args) or 0


if __name__ == "__main__":
    sys.exit(main())
