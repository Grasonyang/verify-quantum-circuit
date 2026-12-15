"""掛鉤：記下 conversion 進入時 D、N 的 qubit 編號，以及 key 記錄裡跨過 conversion 的 carry[12:] 與 gauge flag。

conversion 期間 live 865 = D(36 字)+N(35 字)=852，再加這 13 個。想知道這 13 個能不能在 conversion 期間
用 CX 暫時清掉（若它們是 D、N 的線性函數），讓 conversion 多 13 個空 qubit。
輸出：<build>/seam_wires.json；並在 conversion 進入處寫 INFO_TAG "@dg:+cv_entry"。
用法：build_mliston.py --hook tools/dqi_gen/port/hooks/record_seam.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'conv_redesign'))
from conv_tags import run_cell  # noqa: E402

REC = {}


def _ids(reg):
    return [q.id for q in reg]


def with_builder(ctx):
    b, V7 = ctx.b, ctx.V7
    old_key = V7.emit_key_prefix

    def key_prefix(*a, **k):
        rec = old_key(*a, **k)
        REC['carry'] = _ids(rec['carry'])
        REC['gauge_flag'] = _ids([rec['gauge'].flag]) if not hasattr(rec['gauge'].flag, '__len__') else _ids(rec['gauge'].flag)
        REC['key_fields'] = sorted(rec.keys())
        return rec
    V7.emit_key_prefix = key_prefix
    cell = run_cell(V7)
    run0 = cell.cell_contents

    def run(builder, D, N, reverse=False, record=None):
        if not reverse:
            REC['D'] = [_ids(w) for w in D]
            REC['N'] = [_ids(w) for w in N]
            REC['live_at_entry'] = builder.num_allocated_qubits
            builder.info_tag('@dg:+cv_entry')
            builder.info_tag('@dg:-cv_entry')
            out = os.path.join(os.getcwd(), 'seam_wires.json')
            with open(out, 'w') as f:
                json.dump(REC, f)
        return run0(builder, D, N, reverse, record)
    cell.cell_contents = run
