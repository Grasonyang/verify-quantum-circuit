"""印出 .kmb 裡每個 "@dg:" INFO_TAG 的指令位置（給 dqi_replay.py --dump-at 用）。
用法：.venv/bin/python tools/dqi_gen/port/tagpos.py <dqi.kmb> [名稱篩選]
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'tools/dqi_gen'))
from kmb_stream import INFO_TAG, Kmb  # noqa: E402
from stage_table import read_tags  # noqa: E402


def positions(path):
    k = Kmb(path)
    tags = read_tags(k)
    pos = []
    for c in k.chunks():
        pos.extend((np.flatnonzero(c.types == INFO_TAG) + c.start).tolist())
    return list(zip(pos, tags))


if __name__ == '__main__':
    flt = sys.argv[2] if len(sys.argv) > 2 else ''
    for p, t in positions(sys.argv[1]):
        if t.startswith('@dg:') and flt in t:
            print(p, t)
