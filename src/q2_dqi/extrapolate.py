"""把 stage_breakdown.py 的小參數結果外推到比賽尺寸 (m, n, b) = (4095, 70, 12)（issue #12）。

成本分兩種：
- 只跟 n 有關的（EEA、初始左移、對齊旋轉）：對每一項用 n 的二次多項式擬合。
- 每個位置一份的（Chien/Forney）：每個位置的 Toffoli 固定，乘上 m。

用法：
    python src/q2_dqi/extrapolate.py out/dqi_breakdown/*.json
    python src/q2_dqi/extrapolate.py --fit-n 20,30,40 out/dqi_breakdown/*.json   # 只用三組參數擬合

若檔案裡有 n=70 的結果（用小 m 實際建出來的），會拿來對照外推值。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TARGET_M = 4095
TARGET_N = 70
PAPER_TOTAL = 5_725_461  # 比賽論文寫的參考電路 Toffoli 數
PAPER_QUBITS = 1_893

# 報告用的分類：(名稱, 判斷函式)。依序比對，第一個符合的就算它的。
BUCKETS = [
    ('EEA 乘加掃描 sweep_positions', lambda r: r['sub'] == 'sweep_positions'),
    ('EEA 求商除法 quotient_div', lambda r: r['sub'] == 'quotient_div'),
    ('EEA B 陣列位移 shift_b_array_right', lambda r: r['sub'] == 'shift_b_array_right'),
    ('EEA A/B 交換 swap_a_and_b', lambda r: r['sub'] == 'swap_a_and_b'),
    ('EEA 控制（flag、度數、停止計數）', lambda r: r['stage'] in ('forward_eea', 'reverse_eea')),
    ('初始左移與還原 initial_shift', lambda r: r['stage'] in ('initial_shift',
                                                         'uncompute_initial_shift')),
    ('Forney 求反元素（Itoh–Tsujii）', lambda r: r['sub'] == 'forney_step'
                                             and 'inverse' in r['builtin']),
    ('Forney 其他（σ=0 判斷、相位）', lambda r: r['sub'] == 'forney_step'),
    ('Chien 對齊旋轉 pre/unalign', lambda r: r['stage'] == 'chien_forney_mbuc'),
]
PER_POSITION = {'Forney 求反元素（Itoh–Tsujii）', 'Forney 其他（σ=0 判斷、相位）'}


def bucket_totals(result: dict) -> dict:
    """把一次量測的子步驟靜態 Toffoli 加總到報告分類。"""
    totals = {name: 0 for name, _ in BUCKETS}
    for row in result['static_toffoli_by_substep']:
        for name, match in BUCKETS:
            if match(row):
                totals[name] += row['static_toffoli']
                break
        else:
            raise ValueError(f'沒有分類的子步驟：{row}')
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('files', nargs='+', type=Path)
    parser.add_argument('--fit-n', default='',
                        help='只用這些 n 擬合，逗號分隔，例如 20,30,40（預設：所有 n < 70 的結果）')
    args = parser.parse_args()

    runs = [json.loads(f.read_text()) for f in args.files]
    runs = [r for r in runs if r['params']['degree'] == 12]
    exact = [r for r in runs if r['params']['n'] == TARGET_N]
    fit = [r for r in runs if r['params']['n'] < TARGET_N]
    if args.fit_n:
        wanted = [int(x) for x in args.fit_n.split(',')]
        fit = [r for r in fit if r['params']['n'] in wanted]
    fit.sort(key=lambda r: r['params']['n'])
    if len(fit) < 3:
        raise SystemExit('至少要三組 n 才能做二次擬合')

    ns = np.array([r['params']['n'] for r in fit], dtype=float)
    per_run = [bucket_totals(r) for r in fit]
    print('擬合用的參數 (m, n)：', [(r['params']['m'], r['params']['n']) for r in fit])

    predicted = {}
    for name, _ in BUCKETS:
        if name in PER_POSITION:
            # 每個位置的成本：總數 / m，各組應該一樣
            per_pos = [t[name] / r['params']['m'] for t, r in zip(per_run, fit)]
            predicted[name] = float(np.mean(per_pos)) * TARGET_M
        else:
            ys = np.array([t[name] for t in per_run], dtype=float)
            coeffs = np.polyfit(ns, ys, 2)
            predicted[name] = float(np.polyval(coeffs, TARGET_N))

    # 工作 qubit：常駐部分對 n 線性，加上固定的暫存峰值
    live = np.array([r['live_qubits_by_stage']['forward_eea']['allocated_at_entry']
                     - r['syndrome_qubits'] for r in fit], dtype=float)
    transient = [r['num_qubits'] - r['syndrome_qubits'] - l for r, l in zip(fit, live)]
    live_fit = np.polyfit(ns, live, 1)
    q_pred = TARGET_N * 12 + np.polyval(live_fit, TARGET_N) + max(transient)

    total = sum(predicted.values())
    exact_buckets = None
    if exact:
        e = exact[0]
        exact_buckets = bucket_totals(e)
        for name in PER_POSITION:
            exact_buckets[name] = exact_buckets[name] / e['params']['m'] * TARGET_M
        exact_total = sum(exact_buckets.values())

    print(f'\n外推到 (m, n, b) = ({TARGET_M}, {TARGET_N}, 12)，靜態 Toffoli：')
    header = f"{'項目':34s} {'外推':>12s} {'占比':>7s}"
    if exact_buckets:
        header += f" {'n=70 實測':>12s} {'誤差':>7s}"
    print(header)
    for name, _ in BUCKETS:
        line = f'{name:34s} {predicted[name]:12.0f} {predicted[name] / total:7.1%}'
        if exact_buckets:
            diff = predicted[name] / max(exact_buckets[name], 1) - 1
            line += f' {exact_buckets[name]:12.0f} {diff:7.2%}'
        print(line)
    line = f"{'合計':34s} {total:12.0f} {1:7.1%}"
    if exact_buckets:
        line += f' {exact_total:12.0f} {total / exact_total - 1:7.2%}'
    print(line)
    print(f'論文寫的參考電路：{PAPER_TOTAL:,} Toffoli、{PAPER_QUBITS:,} qubits')
    print(f'qubit 外推：常駐工作區 ≈ {live_fit[0]:.2f}·n + {live_fit[1]:.1f}，'
          f'暫存峰值 {max(transient):.0f}，Q ≈ {q_pred:.0f}')


if __name__ == '__main__':
    main()
