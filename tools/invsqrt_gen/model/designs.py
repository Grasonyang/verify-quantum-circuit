"""窄列設計的完整評估：每列挑最好的免費進位輸入，再貪婪地把列疊起來，量 LP 重調後的最小餘裕與預估成本。

設計 = 對 e7528f5d 正向電路的改寫（narrow.py：拿掉該列最低位的 MAJ，進位輸入改用現成的線）。
LP 口徑：
  big     不含 x ≤ 255（那 255 個 x 的相位靠 9015–10560 一段依原值調好的邏輯，要另外重推）
  smooth  再拿掉「改動造成 |Δ誤差| > 4 tol 的大 x」（同一個機制在大 x 上的少數例外）＝樂觀上限
成本：ΔToffoli = 正向實測差 × 2（假設反算段每列也省 1 個，推估，沒有建出來）；
rotation 用 LP 的最小餘裕照官方公式（每個 0.56·log2(1/ε)+5.3 T）。

用法：uv run python tools/invsqrt_gen/model/designs.py > out/invsqrt_gen/model/designs.jsonl
"""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from ana import XS  # noqa: E402
from narrow import Eng, narrow_edits, parse_rows  # noqa: E402

CINS = ('a0', '~a0', 'b0', '~b0', 'c0', '~c0')
# 候選列：各除法的最後幾列（越前面的列，餘數誤差被放大越多，單列就超出容許好幾百倍）
CAND = list(range(10, 17)) + list(range(23, 34)) + list(range(54, 65))
C_BASE = 1669.7779322884521   # e7528 每 shot C（模型口徑）


def main():
    e = Eng('e7528')
    e.calibrate()
    rows = parse_rows(e.ops, 0, e.fwd_end)
    b = e.forward({})
    base_err = e.error(b['theta'])
    base_margin = float((e.tolf - np.abs(base_err)).min())
    base_rot = e.rot_cost(base_margin)[1]
    small = XS <= 255

    def full(choice, tag):
        ed = narrow_edits(e.ops, rows, choice)
        r = e.forward(ed)
        err = e.error(r['theta'])
        d = (err - base_err) / e.tolf
        gross = (np.abs(d) > 4) & ~small
        res = {'design': tag, 'rows': {str(k): list(v) for k, v in choice.items()}, 'd_ccx_fwd': r['d_ccx_fwd'],
               'gross_big_x': int(gross.sum()), 'fail_small_raw': int((np.abs(err[small]) > e.tolf[small]).sum()),
               'delta_p001_p999': [float(np.percentile(d[~small & ~gross], 0.1)), float(np.percentile(d[~small & ~gross], 99.9))]}
        for lab, ex in (('big', small), ('smooth', small | gross)):
            try:
                _, _, m = e.refit(r['bits'], err, exclude=ex)
                rc = e.rot_cost(m)
                res[f'lp_{lab}'] = {'margin_turn': m / 2**64}
                if rc:
                    c = C_BASE + 2 * r['d_ccx_fwd'] + rc[1] - base_rot
                    res[f'lp_{lab}'].update(rot_eq_delta=rc[1] - base_rot, c_per_shot=c, cost=36 * c)
            except RuntimeError as ex2:
                res[f'lp_{lab}'] = {'error': str(ex2)}
        return res

    # 1. 每列挑 Δ 誤差分佈最窄的進位輸入（只跑正向，不跑 LP）
    best = {}
    for ri in CAND:
        if len(rows[ri]['majs']) < 2:
            continue
        opts = []
        for cin in CINS:
            for keep in ((True, False) if rows[ri]['x0'] else (True,)):
                r = e.forward(narrow_edits(e.ops, rows, {ri: (cin, keep)}))
                d = (e.error(r['theta']) - base_err) / e.tolf
                dd = np.abs(d[~small])
                opts.append((float(np.percentile(dd, 99.9)), int((dd > 4).sum()), cin, keep))
        opts.sort()
        best[ri] = opts[0]
        print(json.dumps({'row': ri, 'pos': rows[ri]['majs'][0][0], 'best': opts[0][2:], 'p999_abs_delta': opts[0][0],
                          'gross': opts[0][1], 'all': opts}), flush=True)
    # 2. 單列完整評估
    singles = {}
    for ri, (_, _, cin, keep) in best.items():
        res = full({ri: (cin, keep)}, f'row{ri}')
        singles[ri] = res
        print(json.dumps(res), flush=True)
    # 3. 貪婪疊加：照單列 smooth 餘裕由大到小加，餘裕 > 0 才留
    order = sorted(singles, key=lambda ri: -singles[ri]['lp_smooth'].get('margin_turn', -1))
    choice = {}
    for ri in order:
        trial = dict(choice)
        trial[ri] = best[ri][2:]
        res = full(trial, 'greedy+' + str(ri))
        print(json.dumps(res), flush=True)
        if res['lp_smooth'].get('margin_turn', -1) > 0:
            choice = trial
    print(json.dumps({'final_greedy_rows': {str(k): list(v) for k, v in choice.items()}}), flush=True)


if __name__ == '__main__':
    main()
