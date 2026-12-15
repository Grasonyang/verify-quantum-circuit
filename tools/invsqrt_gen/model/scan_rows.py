"""單列窄化掃描（LP 不含 x ≤ 255；那 255 個 x 另外記 fail_small）：每一列（指定範圍）各試 6 種免費進位輸入，量全部 x 的誤差與 LP 重調後的最小餘裕。

用法：uv run python tools/invsqrt_gen/model/scan_rows.py e7528 17-33,45-64,2-16 > out/invsqrt_gen/model/scan/rows-e7528.jsonl
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from ana import XS, norm  # noqa: E402
from narrow import Eng, narrow_edits, parse_rows  # noqa: E402

CINS = ('a0', '~a0', 'b0', '~b0', 'c0', '~c0')


def main():
    name = sys.argv[1]
    sel = []
    for part in sys.argv[2].split(','):
        a, b = part.split('-')
        sel += list(range(int(a), int(b) + 1))
    e = Eng(name)
    e.calibrate()
    rows = parse_rows(e.ops, 0, e.fwd_end)
    m, k = norm(XS)
    small = XS <= 255
    for ri in sel:
        if len(rows[ri]['majs']) < 2:
            continue
        for cin in CINS:
            for keep in ((True, False) if rows[ri]['x0'] else (True,)):
                t0 = time.time()
                ed = narrow_edits(e.ops, rows, {ri: (cin, keep)})
                res = e.evaluate(ed, exclude=small)
                rel = np.abs(res.pop('err')) / e.tolf
                res.update(row=ri, pos=rows[ri]['majs'][0][0], cin=cin, keep_x0=keep,
                           max_ratio_big=float(rel[~small].max()), max_ratio_small=float(rel[small].max()),
                           fail_small=int((rel[small] > 1).sum()), sec=round(time.time() - t0, 1))
                print(json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
