"""把 dqi_kmb_profile.py 與 dqi_replay.py 的輸出整理成表格（issue #22）。

    python tools/dqi_structure_report.py out/dqi_profile/d856 [out/dqi_replay/d856_salt_default ...]

印出 Markdown：
1. 大階段（古典前處理／正向／掃描／反向）的靜態 Toffoli、條件 Toffoli、指令數，
   有重播結果時再加上每發平均 Toffoli（動態）。
2. Toffoli 最多的「忙碌區塊」：live qubit 數高於門檻（預設 852）的連續區段。
3. live qubit 數：靜態上界（profile）與重播實測下界（任一發不是 0 的 qubit 數）。
4. 重播找到的失敗 shot。
大階段的切法：
- 古典前處理 = 第一個動到 qubit 的指令之前。
- 掃描 = 量子區段裡「條件 bit 是 MBUC 輸入 E_j」最長的一串連續 bin，再擴大到所在的忙碌區塊。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def busy_blocks(pos, level, num_ops, threshold):
    """live 數大於 threshold 的連續區段：[(start, end, 峰值)]。"""
    nxt = np.append(pos[1:], num_ops)
    above = level > threshold
    blocks = []
    cur = None
    for a, b, lv, up in zip(pos, nxt, level, above):
        if not up:
            if cur:
                blocks.append(tuple(cur))
            cur = None
        elif cur is None:
            cur = [int(a), int(b), int(lv)]
        else:
            cur[1] = int(b)
            cur[2] = max(cur[2], int(lv))
    if cur:
        blocks.append(tuple(cur))
    return blocks


def full_live_curve(d, num_ops):
    """profile 的 live 曲線，加上「症狀 qubit 在第一次用到前就持有輸入」。"""
    iv = d['intervals']
    syn = d['q_syndrome']
    first = np.full(len(syn), num_ops)
    np.minimum.at(first, iv[:, 0], iv[:, 1])
    extra = first[syn]
    pos = np.concatenate([iv[:, 1], iv[:, 2] + 1, np.zeros(len(extra), np.int64), extra])
    delta = np.concatenate([np.ones(len(iv)), -np.ones(len(iv)), np.ones(len(extra)),
                            -np.ones(len(extra))]).astype(np.int64)
    order = np.argsort(pos, kind='stable')
    pos, level = pos[order], np.cumsum(delta[order])
    keep = np.ones(len(pos), dtype=bool)
    keep[:-1] = pos[1:] != pos[:-1]
    return pos[keep], level[keep]


def level_at(pos, level, points):
    return level[np.searchsorted(pos, points, side='right') - 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('profile_dir', type=Path)
    parser.add_argument('replays', type=Path, nargs='*')
    parser.add_argument('--threshold', type=int, default=852)
    parser.add_argument('--top', type=int, default=15)
    args = parser.parse_args()

    summary = json.loads((args.profile_dir / 'summary.json').read_text())
    d = np.load(args.profile_dir / 'profile.npz')
    num_ops = summary['header']['num_ops']
    nq = summary['header']['num_qubits']
    tof = d['toffoli']            # (位置, 種類, q0, q1, q2, 是否條件)
    tpos = tof[:, 0]
    pos, level = full_live_curve(d, num_ops)
    blocks = busy_blocks(pos, level, num_ops, args.threshold)

    # 大階段
    B = int(d['bin'])
    first_quantum = int(d['intervals'][:, 1].min())
    ebins = np.flatnonzero((d['tl_cond_e'] > 0) & (np.arange(len(d['tl_cond_e'])) * B > first_quantum))
    runs = np.split(ebins, np.flatnonzero(np.diff(ebins) > 1) + 1)
    scan_run = max(runs, key=len)
    scan_lo, scan_hi = int(scan_run[0]) * B, int(scan_run[-1] + 1) * B
    for a, b, _ in blocks:   # 擴大到所在的忙碌區塊
        if a <= scan_lo < b:
            scan_lo = a
        if a < scan_hi <= b:
            scan_hi = b
    stages = [('古典前處理', 0, first_quantum), ('正向（解 key equation 等）', first_quantum, scan_lo),
              ('逐位置掃描（讀 E_j）', scan_lo, scan_hi), ('反向（還原）', scan_hi, num_ops)]

    replays = [json.loads((p / 'replay.json').read_text()) for p in args.replays]

    def dynamic(r, a, b):
        cuts = np.array(r['cuts'])
        seg = np.array(r['segment_toffoli_per_shot'])
        # 段 k = [cuts[k], cuts[k+1])，依段的中點歸到階段
        mid = (cuts[:-1] + cuts[1:]) / 2
        return float(seg[(mid >= a) & (mid < b)].sum())

    print(f"## 電路：{summary['file']}\n")
    print(f"Q={nq}（症狀 {summary['syndrome_qubits']} + workspace {summary['workspace_qubits']}），"
          f"指令 {num_ops:,}，靜態 Toffoli {len(tof):,}（無條件 {summary['toffoli_unconditional']:,}、"
          f"古典條件下 {summary['toffoli_conditional']:,}）\n")
    head = '| 階段 | 指令範圍 | 指令數 | 靜態 T | 條件 T |'
    line = '|---|---|---:|---:|---:|'
    for r in replays:
        head += f" 每發 T（salt={r['salt'][:8] or '預設'}） |"
        line += '---:|'
    print(head)
    print(line)
    for name, a, b in stages:
        i0, i1 = np.searchsorted(tpos, [a, b])
        row = (f'| {name} | {a / 1e6:.2f}M–{b / 1e6:.2f}M | {b - a:,} | {i1 - i0:,} | '
               f'{int(tof[i0:i1, 5].sum()):,} |')
        for r in replays:
            row += f' {dynamic(r, a, b):,.1f} |'
        print(row)
    row = f'| 合計 | | {num_ops:,} | {len(tof):,} | {int(tof[:, 5].sum()):,} |'
    for r in replays:
        row += f" {r['mean_toffoli']:,.4f} |"
    print(row + '\n')

    print(f'### Toffoli 最多的忙碌區塊（live > {args.threshold}）\n')
    print('| 開始 | 結束 | 指令數 | live 峰值 | 靜態 T | 條件 T | 階段 |')
    print('|---:|---:|---:|---:|---:|---:|---|')
    rows = []
    for a, b, pk in blocks:
        i0, i1 = np.searchsorted(tpos, [a, b])
        stage = next(n for n, s, e in stages if s <= a < e)
        rows.append((i1 - i0, a, b, pk, int(tof[i0:i1, 5].sum()), stage))
    for t, a, b, pk, tc, st in sorted(rows, reverse=True)[:args.top]:
        print(f'| {a:,} | {b:,} | {b - a:,} | {pk} | {t:,} | {tc:,} | {st} |')
    in_blocks = sum(r[0] for r in rows)
    print(f'\n忙碌區塊共 {len(blocks)} 個，含 {in_blocks:,} 個 Toffoli（{in_blocks / len(tof):.1%}）。\n')

    print('### live qubit 數\n')
    nxt = np.append(pos[1:], num_ops)
    dur = nxt - pos
    for thr in (nq, nq - 2, nq - 6, nq - 10, nq - 12):
        m = level >= thr
        print(f'- 靜態上界 ≥ {thr}：{int(dur[m].sum()):,} 個指令，{int(m.sum())} 段')
    at_peak = tpos[level_at(pos, level, tpos) >= nq]
    print(f'- live 達 {nq} 時執行的 Toffoli：{len(at_peak):,} 個')
    for name, a, b in stages:
        m = (pos < b) & (nxt > a)
        print(f'- {name}：靜態 live 最大 {int(level[m].max())}')
    for r in replays[:1]:   # 切點表只印第一個重播（各 salt 幾乎一樣）
        lb = np.array(r['live_lower_bound_at_cut'])
        cuts = np.array(r['cuts'][1:])
        ub = level_at(pos, level, cuts)
        print(f"\n重播（salt={r['salt'][:8] or '預設'}，{r['shots']:,} 發）各切點："
              f'實測下界最大 {int(lb.max())}，靜態上界最大 {int(ub.max())}')
        print('\n| 切點 | 階段 | 靜態上界 | 實測下界 | 差 |')
        print('|---:|---|---:|---:|---:|')
        for c, u, low in zip(cuts, ub, lb):
            if c >= first_quantum and c < num_ops:
                stage = next(n for n, s, e in stages if s <= c < e)
                print(f'| {c:,} | {stage} | {u} | {low} | {u - low} |')
    print()
    for r in replays:
        print(f"### 失敗 shot（salt={r['salt'] or '預設'}）：value {r['value_errors']}、"
              f"phase {r['phase_errors']}，mean T {r['mean_toffoli']:.4f}\n")
        for f in r['failures']:
            print(f"- batch {f['batch']} shot {f['shot']}：{f['kind']}，weight {f['weight']}，"
                  f"錯的症狀暫存器 {len(f['syndrome_regs_wrong'])} 個，"
                  f"殘留 qubit {f['junk_qubits'][:12]}，"
                  f"最早在 {f['first_bad_op_range']} 出現非 0 的已釋放 qubit")
        print()


if __name__ == '__main__':
    main()
