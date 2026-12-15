"""模型的預測力檢查：第一輪實際建出來的 DIV2 變體（check.py 用 kickmix 跑過全部 x），
拿同樣的參數丟進引擎，比 33 個 rotation 位元和總相位。

用法：uv run python tools/invsqrt_gen/model/validate_variants.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import div2  # noqa: E402
import engine  # noqa: E402
from simlib import MAX_X, ROOT  # noqa: E402

CASES = {
    'same': {},
    'r17': {'n_rounds': 17},
    't18hi': {'tail_cin': {18: 'hi'}},
    't18lo': {'tail_cin': {18: 'lo'}},
    't18ctl': {'tail_cin': {18: 'ctl'}},
    'dropd1': {'drop': 1},
}


def params(spec):
    p = div2.Params(n_rounds=spec.get('n_rounds', 18))
    p.tail_cin = dict(spec.get('tail_cin', {}))
    if spec.get('drop'):
        p.div = p.div[spec['drop']:]
        p.fwd_carry = {}
    return p


def main():
    e = engine.Engine()
    e.calibrate()
    out = {}
    for name, spec in CASES.items():
        f = ROOT / 'out' / 'invsqrt_gen' / f'chk-{name}.npz'
        if not f.exists():
            continue
        z = np.load(f)
        fwd, _, _ = div2.emit(params(spec))
        r = e.forward({div2.FWD_RANGE: fwd})
        rb = np.unpackbits(z['bits'], axis=1, count=MAX_X)
        same_theta = r['theta'] == z['theta']
        out[name] = {'rot_bits_differ_x': int((rb != r['bits']).any(axis=0).sum()),
                     'theta_differ_x': int((~same_theta).sum()),
                     'theta_differ_first': (np.flatnonzero(~same_theta)[:12] + 1).tolist(),
                     'd_ccx_fwd': r['d_ccx_fwd']}
        print(name, json.dumps(out[name]), flush=True)
    (engine.OUT / 'validate_variants.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
