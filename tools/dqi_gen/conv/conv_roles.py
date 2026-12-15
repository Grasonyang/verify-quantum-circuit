"""把 conversion 的 Toffoli 依「角色」分類（源多項式鏈、payload、除法、border、葉、final cells…），正向／返回分開。

輸入：../conv_redesign/conv_table.py 產生的 *.raw.json（標記路徑 → 靜態 Toffoli）。
xform 的乘法在標記上分不出是源鏈還是 payload，這裡按每層公式拆：
  第 n 層（fw17…fw03）：源鏈 c、e 各算一次再還原一次 = 2(2n-3) 個乘法；payload 尾巴 = 2(n-2) 個。
  拆完會檢查兩者相加等於量到的 xform 乘法數。
用法：python tools/dqi_gen/conv/conv_roles.py out/dqi_gen/conv/base_table.raw.json
"""
import collections
import json
import sys

rows = json.load(open(sys.argv[1]))['rows']
MUL = 42
role = {'cv_fwd': collections.Counter(), 'cv_ret': collections.Counter()}
for name, r in rows.items():
    p = name.split('/')
    top = p[0]
    if top not in role or not r['T']:
        continue
    lv = [x for x in p if x.startswith('fw')]
    rest = [x for x in p[1:] if not x.startswith('fw')]
    key = '/'.join(rest)
    if 'xform' in rest:
        n = int(lv[-1][2:])
        chain, pay = 2 * (2 * n - 3), 2 * (n - 2)
        assert r['T'] == (chain + pay) * MUL, (name, r['T'], chain, pay)
        role[top]['源鏈 c/e 計算＋還原（xform）'] += chain * MUL
        role[top]['payload 尾巴（xform）'] += pay * MUL
    elif rest and rest[0] == 'centre_fused':
        role[top]['葉（centre）'] += r['T']
    elif rest and rest[0] == 'final_cells':
        role[top]['final cells（含 top_trace）'] += r['T']
    elif not lv and key in ('mul12',):
        role[top]['border：U+=A·H、B=Be+q·A 及還原'] += r['T']
    elif not lv:
        role[top]['頂層純量除法（scalar_div、mul_keep）'] += r['T']
    elif key in ('mul12', 'product24', 'inplace24/product24'):
        role[top]['payload 殘值打包（cross／pencil）'] += r['T']
    else:
        role[top]['每層 GF(2^24) 除法與還原'] += r['T']
keys = sorted(set(role['cv_fwd']) | set(role['cv_ret']), key=lambda k: -(role['cv_fwd'][k] + role['cv_ret'][k]))
print(f"{'角色':40s} {'正向':>8s} {'返回':>8s} {'合計':>8s}")
for k in keys:
    f, b = role['cv_fwd'][k], role['cv_ret'][k]
    print(f'{k:40s} {f:8d} {b:8d} {f + b:8d}')
tf, tb = sum(role['cv_fwd'].values()), sum(role['cv_ret'].values())
print(f"{'合計':40s} {tf:8d} {tb:8d} {tf + tb:8d}")
