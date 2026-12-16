"""完整設計搜尋：除數寬 w（8、9、10）× 有沒有線性係數 β，各段精度重新推導，全部 x 算誤差，估價。

模型（全部 3,133,452 個 x，整數運算；沿用 tools/invsqrt_familyc_model.py 的 family C 架構，加 β）：
  D = s >> (11 − w)，A = D·2^(11−w)                 s = isqrt(m)
  E = floor(√m·2^F) − A·2^F                           除法一（e 到 2^-F）
  U = floor(E·2^Ub / (A·2^F))                         除法二（u 到 2^-Ub）
  N = 2^W − U·2^(W−Ub) − β項 + floor(c2·u_h²)        β項 = Σ ±floor(U / 2^(Ub−W+sh_i))，β = Σ ±2^-sh_i
  φ = 2^k·N/A，對齊 2^-36 四捨五入                    主除法 + 平移（理想化）
N 另加一個免費常數把誤差置中（電路裡就是改常數）。

校準：w = 9、無 β、e7528 的位寬（F 15、Ub 25、Hf 18、W 27）在模型裡的 max |誤差|/tol 當門檻
（模型 0.930；真電路 W 在 9015 的實測範圍 [−1.07, +0.94]，LP 後 0.9988）。設計比的是「同門檻下要多少位寬」。

價格（每 shot Toffoli，正向 + 反算）：沿用 familyc_model 的 stage_cost（e7528／19ac00a3 實測單價），
F、W 每多 1 位 = 正向 1 列 8 Toffoli（反算照實測倍率），β 每一項 = 加進 u² 累加器的位數（正向）×（1 + 反算倍率），
rotation 依最小餘裕（33 × 0.56·log2(1/ε)/4），qubit 用 familyc_model 的下界（每 +1 qubit +2.78%）。

用法：uv run python tools/invsqrt_gen/model/betasearch.py [--quick]
輸出：out/invsqrt_gen/model/betasearch.json
"""
from __future__ import annotations

import dataclasses
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools'))
import invsqrt_familyc_model as fc  # noqa: E402
import invsqrt_plan1_model as plan1  # noqa: E402

OUT = ROOT / 'out' / 'invsqrt_gen' / 'model' / 'betasearch.json'
BASE_COST = 60111.997  # e7528 官方
BASE_C = BASE_COST / 36


@dataclasses.dataclass
class P:
    w: int = 9
    F: int = 15
    Ub: int = 25
    Hf: int = 18
    W: int = 27
    c2q: int = 4080       # c2·2^Bc（e7528 校準點 1 − 2^-8）
    Bc: int = 12
    beta: tuple = ()      # ((符號, sh), ...)：β = Σ 符號·2^-sh（加在 u 的係數上：1 + β）
    OB: int = 36          # 輸出（主除法商）對齊到 2^-OB 圈


def model(p, xs, target, tolf, want=False):
    m, k, _ = plan1.normalize(xs, 2)
    s = fc.isqrt_array(m)
    sh = 11 - p.w
    D = s >> sh
    A = D << sh
    E = fc.isqrt_array(m << (2 * p.F)) - (A << p.F)
    a = p.Ub - p.F - sh
    if a < 0:
        raise OverflowError
    U = (E << a) // D
    Hf = min(p.Hf, p.Ub)
    uh = U >> (p.Ub - Hf)
    d2 = 2 * Hf + p.Bc - p.W
    sq = uh * uh * p.c2q
    term2 = sq >> d2 if d2 >= 0 else sq << -d2
    N = (1 << p.W) - (U << (p.W - p.Ub) if p.W >= p.Ub else U >> (p.Ub - p.W)) + term2
    bterm = np.zeros_like(N)
    for sg, b in p.beta:
        t = p.Ub - p.W + b
        bterm += sg * (U >> t if t >= 0 else U << -t)
    N = N - bterm
    pp = plan1.Params(out_bits=p.OB, out_mode='round')

    def err(bias):
        phi = plan1.phase_units(N + bias, p.W, k, D, sh, pp)
        units = phi.astype(np.uint64) << np.uint64(64 - p.OB)
        return (units - target).view(np.int64).astype(np.float64)

    bias = 0
    for _ in range(4):
        r = err(bias) / tolf
        step = -int(round((r.max() + r.min()) / 2 / 2.0 ** (24 - p.W)))
        if step == 0:
            break
        bias += step
    e = err(bias)
    ratio = np.abs(e) / tolf
    out = {'max_ratio': float(ratio.max()), 'min_margin': float((tolf - np.abs(e)).min()), 'bias': bias}
    if want:
        out.update(U=U, E=E, uh=uh, bterm=bterm)
    return out


def widths(p, r):
    n_u = int(r['U'].max()).bit_length()
    n_h = max(0, min(p.Hf, p.Ub) - (p.Ub - n_u))
    nb = [int(np.abs(r['U'] >> max(0, p.Ub - p.W + b)).max()).bit_length() for _, b in p.beta]
    return {'n_u': n_u, 'n_h': n_h, 'beta_bits': nb, 'e_bits': int(r['E'].max()).bit_length()}


def price(p, wd, margin, ref):
    """回傳 (ΔToffoli 正反合計, Δrotation, Q, C, cost)。ref = 校準點的 (wd, rot)。"""
    prm = fc.Params(w=p.w, F=p.F, Ub=p.Ub, Hf=p.Hf, W=p.W)
    fcw = {'u 有效位（除法二輪數）': wd['n_u'], 'u² 視窗': wd['n_h'], 'u³ 視窗': 0}
    rprm = fc.Params()
    rw = {'u 有效位（除法二輪數）': ref['wd']['n_u'], 'u² 視窗': ref['wd']['n_h'], 'u³ 視窗': 0}
    c, c0 = fc.stage_cost(prm, fcw), fc.stage_cost(rprm, rw)
    d_div = sum(c[k] - c0[k] for k in ('除法一（e 到 2^-14）', '除法二（u = e/4D）'))
    d_core = sum(c[k] - c0[k] for k in ('二階項（u² 視窗 10 bit）', '主除法（26 輪）'))
    d_div += 8 * (p.F - 15)
    d_core += 8 * (p.W - 27) + sum(wd['beta_bits']) + 8 * (p.OB - 36)
    d_tof = d_div * (1 + fc.UNCOMP_DIV) + d_core * (1 + fc.UNCOMP_CORE)
    rot = plan1.rotation_cost(margin, 33)[2]
    d_rot = rot - ref['rot'] + 7.15 * (p.OB - 36)   # 輸出多 1 位 ≈ 多 1 個 rotation
    dq = fc.qubit_delta(prm, fcw, rw)
    q = 36 + max(0, max(dq.values()))
    C = BASE_C + d_tof + d_rot
    return {'d_toffoli': round(d_tof, 2), 'd_rot': round(d_rot, 2), 'qubits_lb': q, 'qubit_terms': dq,
            'C': round(C, 2), 'cost': round(q * C, 1), 'cost_if_36q': round(36 * C, 1)}


def main(quick=False):
    t0 = time.time()
    xs, target, tol = fc.reference_arrays()
    tolf = tol.astype(np.float64)
    base = P()
    r0 = model(base, xs, target, tolf, want=True)
    ref = {'wd': widths(base, r0), 'rot': plan1.rotation_cost(r0['min_margin'], 33)[2]}
    limit = r0['max_ratio']
    print(f'校準點（w9 無 β，e7528 位寬）：max {limit:.4f}，margin {r0["min_margin"] / 2**64:.3e}，寬度 {ref["wd"]}', flush=True)
    # β 候選（多項式下限 LP 的 β：w8 −3.39e-5、w9 −8.53e-6、w10 −2.14e-6；trunc 模式 β < 0 → N 加）
    betas = {
        8: [(), ((-1, 15),), ((-1, 15), (-1, 18)), ((-1, 15), (-1, 19)), ((-1, 15), (-1, 17))],
        9: [(), ((-1, 17),), ((-1, 17), (-1, 20)), ((-1, 17), (-1, 19)), ((-1, 16), (1, 18))],
        10: [(), ((-1, 19),), ((-1, 19), (-1, 21))],
    }
    rows = []
    for w in (8, 9, 10):
        for beta in betas[w]:
            # c2 粗掃（Bc 12）
            best = None
            for c2q in range(4010, 4097, 3 if not quick else 9):
                p = P(w=w, F=16, Ub=30, Hf=24, W=28, c2q=c2q, beta=beta)
                try:
                    r = model(p, xs, target, tolf)
                except OverflowError:
                    continue
                if best is None or r['max_ratio'] < best[0]:
                    best = (r['max_ratio'], c2q)
            c2q = best[1]
            for c in range(c2q - 2, c2q + 3):
                r = model(P(w=w, F=16, Ub=30, Hf=24, W=28, c2q=c, beta=beta), xs, target, tolf)
                if r['max_ratio'] < best[0]:
                    best = (r['max_ratio'], c)
            c2q = best[1]
            print(f'w{w} β{beta}: c2 = {c2q / 4096:.5f}，寬鬆位寬 max {best[0]:.4f}', flush=True)
            # F、W 各試三種；Ub、Hf 二分到剛好過門檻
            for F, W in itertools.product((14, 15, 16), (26, 27, 28)):
                def ok(ub, hf):
                    try:
                        r = model(P(w=w, F=F, Ub=ub, Hf=hf, W=W, c2q=c2q, beta=beta), xs, target, tolf)
                    except OverflowError:
                        return False, None
                    return r['max_ratio'] <= limit, r
                if not ok(30, 24)[0]:
                    continue
                lo, hi = F + (11 - w), 30
                while lo < hi:
                    mid = (lo + hi) // 2
                    if ok(mid, 24)[0]:
                        hi = mid
                    else:
                        lo = mid + 1
                ub = lo
                hf = None
                for ub2 in (ub, ub + 1, ub + 2):
                    lo, hi = 4, min(24, ub2)
                    if not ok(ub2, hi)[0]:
                        continue
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if ok(ub2, mid)[0]:
                            hi = mid
                        else:
                            lo = mid + 1
                    p = P(w=w, F=F, Ub=ub2, Hf=lo, W=W, c2q=c2q, beta=beta)
                    r = model(p, xs, target, tolf, want=True)
                    wd = widths(p, r)
                    pr = price(p, wd, r['min_margin'], ref)
                    row = {'w': w, 'beta': [list(b) for b in beta], 'c2': c2q / 4096, 'F': F, 'Ub': ub2, 'Hf': lo,
                           'W': W, 'max_ratio': round(r['max_ratio'], 4),
                           'min_margin_turn': r['min_margin'] / 2**64, 'widths': wd, **pr}
                    rows.append(row)
            print(f'  {time.time() - t0:.0f} 秒，累計 {len(rows)} 組', flush=True)
    rows.sort(key=lambda v: v['cost'])
    OUT.write_text(json.dumps({'limit': limit, 'calibration': {'widths': ref['wd'], 'rot': ref['rot']},
                               'rows': rows}, indent=1, default=int))
    print('\n前 15 名（依 cost，qubit 為下界）：')
    for v in rows[:15]:
        print(f"  w{v['w']} β{v['beta']} c2 {v['c2']:.4f} F{v['F']} Ub{v['Ub']} Hf{v['Hf']} W{v['W']} "
              f"max {v['max_ratio']:.3f} ΔTof {v['d_toffoli']:+.1f} Δrot {v['d_rot']:+.1f} Q≥{v['qubits_lb']} "
              f"cost {v['cost']:,.0f}（36q 時 {v['cost_if_36q']:,.0f}）")
    best36 = sorted(rows, key=lambda v: v['cost_if_36q'])[:10]
    print('\n假設 qubit 不變（36）的前 10 名：')
    for v in best36:
        print(f"  w{v['w']} β{v['beta']} F{v['F']} Ub{v['Ub']} Hf{v['Hf']} W{v['W']} ΔTof {v['d_toffoli']:+.1f} "
              f"Δrot {v['d_rot']:+.1f} Q≥{v['qubits_lb']} {v['qubit_terms']} cost36 {v['cost_if_36q']:,.0f}")


if __name__ == '__main__':
    main(quick='--quick' in sys.argv)
