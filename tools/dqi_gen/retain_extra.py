"""量「多給幾條 qubit 線」時，retained-products 後處理（areebbb 的 retain.py，Apache-2.0）能多省幾個 Toffoli。

背景：同一個 AND 位元算兩次的地方（mliston 889q 電路約 3,940 對），retain.py 會把第一次的結果留在一條「這段時間
剛好是 0 的線」上，第二次就不用再算（每對省 1 個 Toffoli）。原本只用現成的空檔（省 52 個）。
這裡量：如果多配置 k 條專門放這些結果的線（Q 變成 889 + k），可以多省幾個。1 條線值約 750 個 Toffoli。
用法：python tools/dqi_gen/retain_extra.py <dqi.kmx> <retain.py 所在資料夾> [--extra 1,2,4,8]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('kmx', type=Path)
ap.add_argument('code', type=Path)
ap.add_argument('--extra', default='0,1,2,4,8')
ap.add_argument('--base-q', type=int, default=889)
ap.add_argument('--out', type=Path)
a = ap.parse_args()
sys.path.insert(0, str(a.code))
import retain  # noqa: E402

t0 = time.time()
occ, idle, n = retain.scan(str(a.kmx), retain.read_registers(str(a.kmx)))
print(f'掃描完成 {time.time() - t0:.0f}s；{n} 行', flush=True)
res = []
for k in (int(x) for x in a.extra.split(',')):
    extra = [f'q{a.base_q + i}' for i in range(k)]
    for hops in (0, 8):
        _, _, st = retain.plan(occ, idle, first_new_bit=10 ** 7, n_lines=n, extra=extra, max_hops=hops)
        res.append(dict(extra=k, max_hops=hops, **st))
        print(f"多 {k} 條線，max_hops={hops}：可省 {st['toffolis_saved']} 個 Toffoli（{st['hosted']} 對，用到新線的 {st['on_extra']} 對）", flush=True)
if a.out:
    a.out.write_text(json.dumps(res, indent=1))
