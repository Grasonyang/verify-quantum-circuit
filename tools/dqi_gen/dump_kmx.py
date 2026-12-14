"""把 .kmb 的一段指令 [start, stop) 轉成 .kmx 文字（看產生器在某個位置到底吐了什麼）。

用法：python tools/dqi_gen/dump_kmx.py <dqi.kmb> <start> <stop> <out.kmx>
"""
import sys
from pathlib import Path

import kickmix as km

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kmb_stream import Kmb  # noqa: E402

kmb = Kmb(sys.argv[1])
start, stop, out = int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
tmp = out.with_suffix('.seg.kmb')
chunk = next(kmb.chunks(stop - start, start=start, stop=stop))
kmb.write_segment(tmp, chunk)
km.Circuit.from_file(str(tmp), format='kmb').to_file(str(out), format='kmx')
tmp.unlink()
print(out, stop - start, '個指令')
