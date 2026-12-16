"""第二輪設計搜尋：在 betasearch 的模型上加輸出精度 OB、c2 精度 Bc，並直接檢查 35 qubit 的條件。

  A. 每個 (w, β, OB, Bc)：F ∈ {15,16}、W ∈ {26,27,28}，Ub、Hf 二分到剛好過門檻（同 betasearch），估價。
  B. 35 qubit：familyc_model 的下界要求四個峰值區都 −1：w = 8、u 有效位 n_u ≤ 17（= e7528）、
     n_h ≤ 10 − (n_u − 17)。在這個限制下把其他精度放到最寬，看 max |誤差|/tol 能不能 ≤ 門檻。

用法：uv run python tools/invsqrt_gen/model/betasearch2.py   （6 個行程，每個 < 2 GiB，約 10 分鐘）
輸出：out/invsqrt_gen/model/betasearch2.json
"""
from __future__ import annotations

import itertools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import betasearch as bs  # noqa: E402

OUT = bs.ROOT / 'out' / 'invsqrt_gen' / 'model' / 'betasearch2.json'
G = {}


def init():
    xs, target, tol = bs.fc.reference_arrays()
    G.update(xs=xs, target=target, tolf=tol.astype(np.float64))
    r0 = bs.model(bs.P(), xs, target, G['tolf'], want=True)
    G['ref'] = {'wd': bs.widths(bs.P(), r0), 'rot': bs.plan1.rotation_cost(r0['min_margin'], 33)[2]}
    G['limit'] = r0['max_ratio']


def run(p, want=False):
    return bs.model(p, G['xs'], G['target'], G['tolf'], want=want)


def best_c2(w, beta, OB, Bc):
    best = None
    lo, hi = int(0.985 * 2**Bc), 2**Bc
    step = max(1, (hi - lo) // 30)
    for c in list(range(lo, hi + 1, step)):
        r = run(bs.P(w=w, F=16, Ub=30, Hf=24, W=28, c2q=c, Bc=Bc, beta=beta, OB=OB))
        if best is None or r['max_ratio'] < best[0]:
            best = (r['max_ratio'], c)
    for c in range(best[1] - step, best[1] + step + 1):
        r = run(bs.P(w=w, F=16, Ub=30, Hf=24, W=28, c2q=c, Bc=Bc, beta=beta, OB=OB))
        if r['max_ratio'] < best[0]:
            best = (r['max_ratio'], c)
    return best[1], best[0]


def task_a(args):
    w, beta, OB, Bc = args
    c2q, loose = best_c2(w, beta, OB, Bc)
    rows = []
    lim = G['limit']
    for F, W in itertools.product((15, 16), (26, 27, 28)):
        def ok(ub, hf):
            try:
                r = run(bs.P(w=w, F=F, Ub=ub, Hf=hf, W=W, c2q=c2q, Bc=Bc, beta=beta, OB=OB))
            except OverflowError:
                return False
            return r['max_ratio'] <= lim
        if not ok(30, 24):
            continue
        lo, hi = 20, 30
        while lo < hi:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if ok(mid, 24) else (mid + 1, hi)
        for ub in (lo, lo + 1):
            a, b = 4, 24
            if not ok(ub, b):
                continue
            while a < b:
                mid = (a + b) // 2
                a, b = (a, mid) if ok(ub, mid) else (mid + 1, b)
            p = bs.P(w=w, F=F, Ub=ub, Hf=a, W=W, c2q=c2q, Bc=Bc, beta=beta, OB=OB)
            r = run(p, want=True)
            wd = bs.widths(p, r)
            pr = bs.price(p, wd, r['min_margin'], G['ref'])
            rows.append({'w': w, 'beta': [list(v) for v in beta], 'OB': OB, 'Bc': Bc, 'c2': c2q / 2**Bc, 'F': F,
                         'Ub': ub, 'Hf': a, 'W': W, 'max_ratio': round(r['max_ratio'], 4),
                         'min_margin_turn': r['min_margin'] / 2**64, 'widths': wd, **pr})
    return {'cfg': [w, [list(v) for v in beta], OB, Bc], 'c2q': c2q, 'loose_max': loose, 'rows': rows}


def task_b(args):
    """35 qubit：w 8、n_u ≤ 17 → Ub ≤ 24；n_h ≤ 10。其餘放寬，掃 β、c2、OB。"""
    beta, OB = args
    best = None
    for Bc in (12, 14):
        c2q, _ = best_c2(8, beta, OB, Bc)
        for c in range(c2q - 3, c2q + 4):
            for F, W in ((16, 28), (17, 28), (16, 29)):
                p = bs.P(w=8, F=F, Ub=24, Hf=24, W=W, c2q=c, Bc=Bc, beta=beta, OB=OB)
                try:
                    r = run(p, want=True)
                except OverflowError:
                    continue
                wd = bs.widths(p, r)
                # 平方視窗 ≤ 10：Hf 取讓 n_h = 10 的值
                hf = 24 - (wd['n_h'] - 10) if wd['n_h'] > 10 else 24
                p2 = bs.P(w=8, F=F, Ub=24, Hf=hf, W=W, c2q=c, Bc=Bc, beta=beta, OB=OB)
                r2 = run(p2, want=True)
                wd2 = bs.widths(p2, r2)
                cand = (r2['max_ratio'], {'beta': [list(v) for v in beta], 'OB': OB, 'Bc': Bc, 'c2': c / 2**Bc,
                                          'F': F, 'W': W, 'Ub': 24, 'Hf': hf, 'widths': wd2,
                                          'max_ratio': round(r2['max_ratio'], 4),
                                          'max_ratio_unlimited_square': round(r['max_ratio'], 4)})
                if best is None or cand[0] < best[0]:
                    best = cand
    return best[1]


def main():
    cfgs = []
    for OB, Bc in itertools.product((35, 36, 37), (12, 14)):
        cfgs.append((9, (), OB, Bc))
        cfgs.append((8, ((-1, 15), (-1, 18)), OB, Bc))
    for OB in (36, 37):
        cfgs.append((9, ((-1, 17),), OB, 14))
        cfgs.append((8, ((-1, 15), (-1, 17)), OB, 14))
    bcfg = [(b, OB) for b in ((), ((-1, 15),), ((-1, 15), (-1, 18)), ((-1, 15), (-1, 17))) for OB in (36, 37)]
    with Pool(6, initializer=init) as pool:
        resb = pool.map(task_b, bcfg)
        print('35 qubit（w8、Ub 24、平方視窗 ≤ 10）：', flush=True)
        for v in sorted(resb, key=lambda v: v['max_ratio']):
            print('  ', json.dumps(v, default=int), flush=True)
        resa = pool.map(task_a, cfgs)
    init()
    rows = sorted([r for v in resa for r in v['rows']], key=lambda v: v['cost'])
    OUT.write_text(json.dumps({'limit': G['limit'], 'designs': rows, 'q35': resb,
                               'configs': [{k: v[k] for k in ('cfg', 'c2q', 'loose_max')} for v in resa]},
                              indent=1, default=int))
    print(f"門檻 {G['limit']:.4f}；前 12 名（cost 用 qubit 下界）：")
    for v in rows[:12]:
        print(f"  w{v['w']} β{v['beta']} OB{v['OB']} Bc{v['Bc']} F{v['F']} Ub{v['Ub']} Hf{v['Hf']} W{v['W']} "
              f"max {v['max_ratio']:.3f} ΔTof {v['d_toffoli']:+.1f} Δrot {v['d_rot']:+.1f} Q≥{v['qubits_lb']} "
              f"cost {v['cost']:,.0f}（36q {v['cost_if_36q']:,.0f}）")
    for w in (8,):
        print(f'w{w} 最好（36q 假設）：')
        for v in sorted([r for r in rows if r['w'] == w], key=lambda v: v['cost_if_36q'])[:5]:
            print(f"  β{v['beta']} OB{v['OB']} Bc{v['Bc']} F{v['F']} Ub{v['Ub']} Hf{v['Hf']} W{v['W']} "
                  f"max {v['max_ratio']:.3f} ΔTof {v['d_toffoli']:+.1f} Q≥{v['qubits_lb']} 36q {v['cost_if_36q']:,.0f}")


if __name__ == '__main__':
    main()
