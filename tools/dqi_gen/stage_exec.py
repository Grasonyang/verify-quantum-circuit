"""用重播量每個階段「實際執行」的 Toffoli（條件為假的不算），和 stage_table.py 的靜態數字對照。

做法：讀 stage_table.py 存的 JSON（每段的起點），把這些起點當成 dqi_replay.py 的 --extra-cuts，
重播 2,048 發（官方抽樣的前 8 批），再把每個小段的 Toffoli 加回所屬階段。
用法：python tools/dqi_gen/stage_exec.py <dqi.kmb> <stage_table.json> --out out/dqi_gen/replay/<名稱>
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('kmb', type=Path)
ap.add_argument('table', type=Path)
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--batches', default='0-7')
a = ap.parse_args()

tab = json.loads(a.table.read_text())
starts = sorted((r['first'], nm) for nm, r in tab['rows'].items())
cuts = ','.join(str(p) for p, _ in starts if p > 0)
tool = Path(__file__).resolve().parents[1] / 'dqi_replay.py'
subprocess.run([sys.executable, str(tool), str(a.kmb), '--out', str(a.out), '--batches', a.batches,
                '--group', '8', '--extra-cuts', cuts], check=True, stdout=subprocess.DEVNULL)
rep = json.loads((a.out / 'replay.json').read_text())
shots = rep['shots']
cut = rep['cuts']                       # 小段邊界（指令位置）
per = rep['segment_toffoli_per_shot']    # 每個小段平均每發的 Toffoli
agg = {}
for k, t in enumerate(per):
    # 切點可能被往前挪到條件區塊外，用小段中點判斷它屬於哪個階段
    mid = (cut[k] + cut[k + 1]) // 2
    nm = [n for p, n in starts if p <= mid][-1]
    agg[nm] = agg.get(nm, 0.0) + t
print(f"{'階段':44s} {'靜態T':>8s} {'執行T/發':>10s} {'差':>8s}")
tot = 0.0
for p, nm in starts:
    ex = agg.get(nm, 0.0)
    tot += ex
    st = tab['rows'][nm]['T']
    if st or ex:
        print(f'{nm:44s} {st:8d} {ex:10.1f} {ex - st:8.1f}')
    tab['rows'][nm]['T_exec'] = ex
print(f"{'合計':44s} {tab['total']['T']:8d} {tot:10.1f} {tot - tab['total']['T']:8.1f}   （重播回報 mean={rep['mean_toffoli']:.1f}，失敗 {rep['value_errors']}+{rep['phase_errors']}）")
tab['exec'] = dict(shots=shots, mean_toffoli=rep['mean_toffoli'], value_errors=rep['value_errors'], phase_errors=rep['phase_errors'])
a.table.write_text(json.dumps(tab, indent=1, ensure_ascii=False))
