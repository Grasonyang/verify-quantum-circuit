"""誤差預算拆解：e7528 位寬放進 betasearch 模型，一次把一段換成（近乎）精確，看 max |誤差|/tol 降多少。

用法：uv run python tools/invsqrt_gen/model/budget.py
"""
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import betasearch as bs  # noqa: E402


def main():
    xs, target, tol = bs.fc.reference_arrays()
    tolf = tol.astype(np.float64)
    base = bs.P()
    out = {}
    for name, ch in [('e7528 位寬', {}), ('除法一精確（F 17）', {'F': 17}), ('除法二精確（Ub 30）', {'Ub': 30}),
                     ('平方精確（Hf 24）', {'Hf': 24}), ('N 精確（W 30）', {'W': 30}), ('輸出精確（OB 40）', {'OB': 40}),
                     ('全部精確（多項式下限）', {'F': 17, 'Ub': 30, 'Hf': 24, 'W': 30, 'OB': 40})]:
        for w in (9, 8):
            p = dataclasses.replace(base, w=w, **ch)
            if w == 8:
                p = dataclasses.replace(p, c2q=4049, beta=((-1, 15), (-1, 18)))
            r = bs.model(p, xs, target, tolf)
            out[f'w{w} {name}'] = round(r['max_ratio'], 4)
            print(f'w{w} {name}: max {r["max_ratio"]:.4f}', flush=True)
    (bs.ROOT / 'out' / 'invsqrt_gen' / 'model' / 'budget.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
