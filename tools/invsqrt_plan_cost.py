"""invsqrt 方案一／方案二的成本組裝（issue #27）。

把兩個工具的結果接起來：
  - tools/invsqrt_plan1_model.py：全部 x 的位元精確模型 → 各暫存器寬度、min_margin → rotation 成本
  - tools/invsqrt_block_bench.py：kickmix 實測的區塊 Toffoli（加減、除法一輪、開根號、平方、乘法）
再加上 19ac00a3 實測的階段成本（tools/invsqrt_profile.py 的輸出）當校準與共用區塊：
  正規化 46.0（正向）、相位階段 63.98（33 個 rotation 與 k 的多工）。

每個方案算：每個方向的 Toffoli、live qubit 峰值（資料 + ancilla）、rotation 數與 eps、C、Q×C。
給兩個數字：樂觀（乘法器成本打五折、ancilla 充足）與實測（照 bench 的建法）。

用法：
  .venv/bin/python tools/invsqrt_plan_cost.py            # 校準表 + 三個方案
  .venv/bin/python tools/invsqrt_plan_cost.py --ancilla 3

記憶體：數值模型 < 1 GiB；區塊電路很小。約 1 分鐘。
"""

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import invsqrt_block_bench as bench  # noqa: E402
import invsqrt_plan1_model as model  # noqa: E402

# 19ac00a3 的實測（tools/invsqrt_profile.py --cuts 876,2067,3894,5631,10577,11620,13493,21115,24540,33136,34689）
# 切點與各段內容：#31（span 追蹤）、#38（tools/invsqrt_familyc_model.py probe、mirror_compare rounds）
REF = {
    "Q": 36,
    "toffoli": 1433.25,
    "C": 1670.216,
    "cost": 60127.77,
    "stages": [  # (指令範圍, 內容, 每 shot Toffoli)
        ("0–875", "正規化 m = x·4^k", 46.00),
        ("876–2066", "開根號 s = isqrt(m)（11 位，非回復，留帶號餘數 c1）", 65.00),
        ("2067–3893", "除法一：開根號往小數延伸，e = √m − 4D 到 2^-14（15 輪，寬 10→13 後截斷）", 129.00),
        ("3894–5630", "除法二：u = e/(4D)，除數 D = s>>2（9 bit），17 輪", 122.00),
        ("5631–10576", "u² 視窗 10 bit（53）＋主除法 y = N/(4D)（26 輪，除數 D，202）＋k 平移（28.5）", 283.50),
        ("10577–11619", "相位：33 rotation + k 多工", 63.98),
        ("11620–13492", "開始反算", 74.22),
        ("13493–21114", "反算迴圈 13 輪（每輪 10.2）", 132.97),
        ("21115–24539", "反算", 84.69),
        ("24540–33135", "除法一二的反算（含 if b2124 修正 44.5）", 327.05),
        ("33136–34688", "開根號反算（正向的鏡像）", 65.00),
        ("34689–35425", "反正規化", 39.52),
    ],
    "norm_fwd": 46.00,
    "phase_stage": 63.98,
    "loop_round": 132.97 / 13,  # 10-bit 餘數的除法一輪
}
DIVISOR_BITS = 7


@dataclasses.dataclass
class Scenario:
    name: str
    prm: model.Params
    n_rot: int = 33
    main_div: str = "nr"  # nr：非回復長除法；bij：方案二的奇數雙射步
    bij_steps: int = 0
    nr_steps_after_bij: int = 0
    claim: str = ""


def calibration(e):
    """19ac00a3 的區塊 vs kickmix 同樣工作的實測。"""
    print("== 校準：19ac00a3 實測 vs kickmix 同樣的工作 ==")
    r10 = bench.bench_div(10, 12, 11)
    r10_tight = bench.bench_div(10, 12, 3)
    print(f"  除法一輪（10-bit 餘數）：19ac00a3 {REF['loop_round']:.2f}；kickmix 非回復一輪 {r10:.2f}"
          f"（ancilla 充足）／{r10_tight:.2f}（ancilla 3）")
    print(f"    → 加法單價倍率 α = {REF['loop_round'] / r10:.2f}（Gemini 假設 1.3–1.5，"
          f"所以「換完整 Gidney 加法器」能省的很少）")
    s9 = bench.bench_sqrt(18, 9, 16)[0]
    s9e, s9q = bench.bench_sqrt(18, 9, e, inplace=True)
    print(f"  開根號：19ac00a3 876–2066 共 {REF['stages'][1][2]:.0f}（11 位根，第 j 位是一次 (j+1)-bit 加減，"
          f"逐位下限）；kickmix 9 位根非回復逐位 {s9:.0f}（ancilla 充足）／就地版 {s9e:.0f}（{s9q} qubit）")
    print("    → 2067–5630 的 251 不是開根號，是除法一（e 到 2^-14，129）與除法二（u = e/4D，122）")
    print()


def run_numeric(prm):
    target, tol = model.reference()
    xs = np.arange(1, model.MAX_X + 1, dtype=np.int64)
    res = model.run_model(prm, xs, target, tol, want_parts=True)
    return res, model.widths(res, prm)


def assemble(sc, e, optimistic):
    """回傳 dict：各區塊 Toffoli（每方向）、qubit 峰值、C、cost。"""
    res, w = run_numeric(sc.prm)
    prm = sc.prm
    n = DIVISOR_BITS
    rnd = bench.bench_div(n, 12, e)  # 7-bit 除數的一輪
    mult_factor = 0.5 if optimistic else 1.0

    blocks = {}
    blocks["正規化"] = REF["norm_fwd"] + (bench.bench_shift(22, 1) + 1 if prm.norm == 1 else 0)
    blocks["開根號 8 位（四捨五入用）"] = bench.bench_sqrt(16, 8, e)[0]
    blocks["四捨五入修正（受控 10-bit 加）"] = bench.bench_add(10, e, control=True)
    blocks[f"除法一 r/s：{w['q1']} 輪"] = w["q1"] * rnd
    blocks[f"除法二 /s：{w['u']} 輪"] = w["u"] * rnd
    sig2 = prm.u2_bits - 6  # |u| < 2^-6：u² 用到的有效位
    cut = 2 * prm.u2_bits - prm.w_bits - 1
    sq, sq_w = bench.bench_square(sig2, cut, 16)
    sig3 = prm.u3_bits - 6 + 1
    mul, mul_w = bench.bench_mul(sq_w, sig3, max(0, sq_w + sig3 - 11), 16)
    blocks[f"u²（{sig2} bit 截斷平方）"] = sq * mult_factor
    blocks[f"u²·(c2 + c3·u)（{sq_w}×{sig3} 乘法）"] = mul * mult_factor
    blocks["|u| 與號位處理（2 次條件取負）"] = 2 * bench.bench_add(sig2, e)
    blocks[f"E 加回 u（{w['u']}-bit 加）"] = bench.bench_add(w["u"], e)
    if prm.norm == 1:
        # p = 1 時係數乘 √2：c1·√2·u 不再是移位，要常數乘法（受控於 p）
        digits = 8  # √2/2 的 CSD 非零位數（23 bit 精度）
        blocks["√2 常數乘法（受 p 控制，8 次加）"] = digits * bench.bench_add(w["u"], e, control=True) * mult_factor
    final_rounds = prm.out_bits - 10  # k = 0 時 φ ≈ 2^-10.5，對齊 2^-36 的非零商位
    if sc.main_div == "nr":
        blocks[f"主除法 N/s：{final_rounds} 輪"] = final_rounds * rnd
    else:
        bij = bench.bench_bij(n, e)
        blocks[f"主除法：{sc.bij_steps} 雙射步 + {sc.nr_steps_after_bij} 非回復輪"] = (
            sc.bij_steps * bij + sc.nr_steps_after_bij * rnd)
    per_dir = sum(blocks.values())
    toffoli = 2 * per_dir + REF["phase_stage"]

    eps, t_rot, rot_eq = model.rotation_cost(res["min_margin"], sc.n_rot)
    C = toffoli + rot_eq

    # qubit：資料暫存器在最擠的兩個時間點（多項式、主除法）＋ ancilla
    k_bits, p_bits, s_bits = 4, (1 if prm.norm == 1 else 0), n
    R = n + 1  # 每次除法留下的餘數
    base = k_bits + p_bits + s_bits + w["u"] + 2 * R  # u 與兩個餘數（r 已經轉成它們）
    poly_peak = base + sq_w + sq_w + mul_w  # 平方結果、AND 暫存、乘積
    # 商比被除數多出來的位；方案二的雙射步不用存商位（商位就是餘數的最低位）
    extra_q = 0 if sc.main_div == "bij" else max(0, prm.out_bits - w["u"])
    div_peak = base + extra_q + R
    # 下界：只算主除法那一刻非留不可的資料（不含 ancilla、不含多項式的暫存）
    Q_low = div_peak
    Q = max(poly_peak, div_peak) + e
    return {
        "res": res, "w": w, "blocks": blocks, "per_dir": per_dir, "toffoli": toffoli,
        "eps": eps, "t_rot": t_rot, "rot_eq": rot_eq, "C": C,
        "poly_peak": poly_peak, "div_peak": div_peak, "Q": Q, "Q_low": Q_low, "cost": Q * C,
        "cost_low": Q_low * C,
        "cost_q37": 37 * C, "cost_q36": 36 * C,
    }


def show(sc, e):
    print(f"== {sc.name} ==")
    if sc.claim:
        print(f"  Gemini 的說法：{sc.claim}")
    out = {}
    for label, opt in (("實測", False), ("樂觀", True)):
        out[label] = assemble(sc, e, opt)
    a = out["實測"]
    res = a["res"]
    print(f"  數值：max |誤差|/tol {res['max_ratio']:.3f}，min_margin {res['min_margin'] / 2**64:.3e} 圈，"
          f"寬度 {a['w']}")
    print(f"  {'區塊（每個方向）':40} {'實測':>8} {'樂觀':>8}")
    for name, value in a["blocks"].items():
        print(f"  {name:40} {value:8.1f} {out['樂觀']['blocks'][name]:8.1f}")
    print(f"  {'每方向合計':40} {a['per_dir']:8.1f} {out['樂觀']['per_dir']:8.1f}")
    print(f"  {'Toffoli/shot（×2 + 相位階段 64）':40} {a['toffoli']:8.1f} {out['樂觀']['toffoli']:8.1f}")
    print(f"  rotation {sc.n_rot} 個 × {a['t_rot']:.2f} T（eps {a['eps']:.2e}）= {a['rot_eq']:.1f} Toffoli-eq")
    print(f"  {'C':40} {a['C']:8.1f} {out['樂觀']['C']:8.1f}")
    print(f"  qubit：主除法時資料 {a['div_peak']}（k 4 + p + s 7 + u {a['w']['u']} + 兩個餘數 16 + 多出的商位"
          f" + 主除法餘數 8）＝下界；多項式時資料 {a['poly_peak']}，+ ancilla {e} → Q = {a['Q']}")
    print(f"  {'cost = Q × C（Q 用下界）':40} {a['cost_low']:8.0f} {out['樂觀']['cost_low']:8.0f}")
    print(f"  {'cost = Q × C（Q 照 bench 的建法）':40} {a['cost']:8.0f} {out['樂觀']['cost']:8.0f}")
    print(f"  {'就算 Q = 36（不可能）':40} {a['cost_q36']:8.0f} {out['樂觀']['cost_q36']:8.0f}"
          f"   （19ac00a3：{REF['cost']:.0f}）")
    print()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ancilla", type=int, default=8, help="加法器可用的 ancilla 數（預設 8，7-bit 除數夠用）")
    args = parser.parse_args()
    e = args.ancilla

    calibration(e)
    plan1 = Scenario(
        "方案一（原案：1-bit 正規化、Chebyshev 係數）",
        model.Params(norm=1, fit="cheb", u_bits=26, u_split=10, w_bits=27, coef_bits=23,
                     u2_bits=19, u3_bits=13),
        claim="Q ≈ 37、Toffoli ≈ 990–1,060、33 rotation、cost ≈ 45,000–47,500")
    plan1b = Scenario(
        "方案一'（2-bit 正規化、係數 1, −1/2, 3/8, −5/16 都是二進位分數）",
        model.Params(norm=2, clamp_lo=64, fit="half", u_bits=26, u_split=11, w_bits=27, coef_bits=4,
                     u2_bits=19, u3_bits=13))
    plan2 = Scenario(
        "方案二（粗估：奇數 s、主除法用雙射步）",
        model.Params(norm=1, s_mode="odd", fit="cheb", u_bits=27, u_split=13, w_bits=29, coef_bits=25,
                     u2_bits=22, u3_bits=17),
        n_rot=43, main_div="bij", bij_steps=24, nr_steps_after_bij=14,
        claim="Q ≈ 30–33、Toffoli ≈ 1,315、43 rotation、cost ≈ 53,200")
    for sc in (plan1, plan1b, plan2):
        show(sc, e)


if __name__ == "__main__":
    main()
