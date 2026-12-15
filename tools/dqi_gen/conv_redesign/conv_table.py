"""把 conv_tags.py 標過的 dqi.kmb 整理成 conversion 的逐項 Toffoli 表（正向 cv_fwd、返回 cv_ret 分開）。

做法：呼叫 ../stage_table.py --tags 取得「標記路徑 → 靜態 Toffoli」，再依路徑裡的名字歸類。
用法：python tools/dqi_gen/conv_redesign/conv_table.py <dqi.kmb> --out out/dqi_gen/conv_redesign/<名稱>_table.json
輸出三張表：(1) 各大階段合計；(2) conversion 依「最內層非乘法的函式」合計；(3) 依 fwalk 層數合計。
記憶體約 1 GiB、時間約 1–2 分鐘。
"""
import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIM = {'mul12', 'product24', 'inplace24', 'repay24', 'inverse_norm', 'invert12'}

ap = argparse.ArgumentParser()
ap.add_argument('kmb', type=Path)
ap.add_argument('--out', type=Path, required=True)
a = ap.parse_args()
raw = a.out.with_suffix('.raw.json')
subprocess.run([sys.executable, str(HERE.parent / 'stage_table.py'), str(a.kmb), '--tags', '--out', str(raw)],
               check=True, stdout=subprocess.DEVNULL)
rows = json.loads(raw.read_text())['rows']
stage = collections.Counter()
leaf = {'cv_fwd': collections.Counter(), 'cv_ret': collections.Counter()}
level = {'cv_fwd': collections.Counter(), 'cv_ret': collections.Counter()}
prim = {'cv_fwd': collections.Counter(), 'cv_ret': collections.Counter()}
for name, r in rows.items():
    parts = name.split('/')
    top = parts[0]
    if top not in leaf:
        stage[top if not top.startswith('(') else top] += r['T']
        continue
    stage[top] += r['T']
    fn = [x for x in parts[1:] if x not in PRIM and not x.startswith('fw')]
    lv = [x for x in parts[1:] if x.startswith('fw')]
    pr = [x for x in parts[1:] if x in PRIM]
    key = (fn[-1] if fn else ('fwalk' if lv else 'finish_map')) + (':' + pr[0] if pr else '')
    leaf[top][key] += r['T']
    level[top][lv[-1] if lv else 'top'] += r['T']
    prim[top][pr[0] if pr else '(其他)'] += r['T']
out = dict(stage=dict(stage), leaf={k: dict(v) for k, v in leaf.items()}, level={k: dict(v) for k, v in level.items()},
           prim={k: dict(v) for k, v in prim.items()})
a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False))
print('== 各階段靜態 Toffoli ==')
for k, v in stage.items():
    if v:
        print(f'  {k:40s} {v:8d}')
print(f"  {'合計':40s} {sum(stage.values()):8d}")
for title, tab in (('依子程序', leaf), ('依 fwalk 層', level), ('依基本運算', prim)):
    print(f'== conversion {title}（正向 / 返回）==')
    keys = sorted(set(tab['cv_fwd']) | set(tab['cv_ret']), key=lambda k: -(tab['cv_fwd'][k] + tab['cv_ret'][k]))
    for k in keys:
        print(f"  {k:40s} {tab['cv_fwd'][k]:8d} {tab['cv_ret'][k]:8d}")
    print(f"  {'合計':40s} {sum(tab['cv_fwd'].values()):8d} {sum(tab['cv_ret'].values()):8d}")
