"""建三份官方參考電路，寫成 .kmx 到 out/kickmix_blocks/refs/，並印出總量。

用法：.venv/bin/python tools/kickmix_blocks/build_refs.py invsqrt|dqi|chem
dqi 參考電路很大（靜態約 570 萬 Toffoli），請單獨跑並限制記憶體。
"""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import kickmix as km

ROOT = Path(__file__).resolve().parents[2]
V = Path.home() / '.datasets/google-vqcc/data/verifiers'
OUT = ROOT / 'out/kickmix_blocks/refs'


def main(task):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if task == 'invsqrt':
        sys.path.insert(0, str(V / 'invsqrt'))
        import nr_reference_circuit as nr
        c = nr.build_nr_circuit(10)
        outs = {'invsqrt': c}
    elif task == 'dqi':
        sys.path.insert(0, str(V / 'dqi'))
        import dqi_reference_circuit as dq
        outs = {'dqi': dq.build_reference_circuit(4095, 70, 12)}
    elif task == 'chem':
        # 官方範例的 angle_words（12 位元、batch 8），照官方說明重建 10 個 ANGLE_k
        sys.path.insert(0, str(V))
        sys.path.insert(0, str(V / 'dfthcsos/example_submission'))
        import angle_k_reference_circuit as ak
        import numpy as np
        words = np.load(Path.home() / '.datasets/google-vqcc/data/sample_submission/dfthcsos/submission.npz')['angle_words']
        deltas = ak.batch_deltas(words, 8)
        outs = {f'chem_angle_k_{k}': ak.build_angle_k_circuit(d, 12) for k, d in enumerate(deltas)}
    else:
        raise SystemExit(task)
    t1 = time.time()
    info = {}
    for name, c in outs.items():
        p = OUT / f'{name}.kmx'
        c.to_file(str(p), format='kmx')
        st = c.operation_statistics()
        info[name] = dict(qubits=c.num_qubits, toffoli_static=st.num_toffoli_like,
                          hmr=st['HMR'] if 'HMR' in st.keys() else 0)
    info['_build_s'] = round(t1 - t0, 1)
    info['_maxrss_gb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
    (OUT / f'{task}.json').write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
