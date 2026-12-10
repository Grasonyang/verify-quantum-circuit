"""dqi 電路的靜態剖面：串流讀 .kmb，不把整個電路載入（issue #22）。

公開最佳 d856de9b 的 dqi.kmb 有 1 GB、1.32 億個指令，整個載入要約 9 GB。
這裡用 tools/kmb_stream.py 一段一段讀（每段預設 400 萬個指令，RSS 約 1 GiB 以內），算：

1. 各種指令的個數；Toffoli（CCX／CCZ／CSWAP）有幾個是古典條件下才執行的。
2. 時間軸（每 bin 預設 10 萬個指令）：各類指令數、Toffoli 數、用到的 MBUC 位置 j 範圍
   （條件 bit 落在 E 暫存器 = 第 j 個位置的 M_j）。
3. 每個 qubit 的 live 區間：qubit 從「釋放」後第一次被用到開始 live，
   到 HMR（量完就歸零）或 R（重設）為止。沒有 HMR／R 的 qubit 從第一次用到最後一次都算 live，
   所以這是「上界」：中間如果被其他閘還原成 0 而閒著，這裡仍算 live。
4. 由區間算出每個時刻的 live qubit 數、峰值與峰值所在的指令位置。

輸出：
    <out>/summary.json   數字摘要
    <out>/profile.npz    時間軸、每個 qubit 的統計、所有 live 區間、所有 Toffoli

用法（先 free -g；ulimit -v 4194304 限 4 GiB）：
    python tools/dqi_kmb_profile.py ~/.datasets/vqcc-public/ozertuu-quantum-sim-linalg-cache/dqi.kmb \
        --out out/dqi_profile/d856
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kmb_stream import (HAS_1B, HAS_1Q, HAS_2Q, HAS_3Q, HAS_COND, HMR_OPS, OP_NAMES,  # noqa: E402
                        POP, PUSH, QMASK, R_OPS, Kmb)

# 事件種類：一般使用、HMR（用完後釋放）、R（之前就釋放，不算使用）
USE, HMR, RESET = 0, 1, 2


class LiveTracker:
    """逐段記錄每個 qubit 的 live 區間（開始、結束的指令位置）。"""

    def __init__(self, num_qubits: int, gap_threshold: int):
        self.open = np.zeros(num_qubits, dtype=bool)        # 目前是否 live
        self.last = np.full(num_qubits, -1, dtype=np.int64)  # 最後一次使用的位置
        self.starts = []   # [(qubit 陣列, 位置陣列)]
        self.ends = []
        self.gap_threshold = gap_threshold
        self.gaps = []     # live 區間內很久沒被碰的空檔（可能其實是閒著的 0）
        self.touches = np.zeros(num_qubits, dtype=np.int64)

    def add(self, qubits: np.ndarray, times: np.ndarray, kinds: np.ndarray) -> None:
        """加入一段的所有事件（不必排序）。"""
        if len(qubits) == 0:
            return
        order = np.lexsort((times, qubits))   # 先依 qubit，再依時間
        q, t, k = qubits[order], times[order], kinds[order]
        first = np.ones(len(q), dtype=bool)
        first[1:] = q[1:] != q[:-1]
        # 事件前的狀態：同一個 qubit 的上一個事件之後的狀態；第一個事件用上一段留下的狀態
        after = k == USE
        before = np.empty(len(q), dtype=bool)
        before[1:] = after[:-1]
        before[first] = self.open[q[first]]
        prev_t = np.empty(len(q), dtype=np.int64)
        prev_t[1:] = t[:-1]
        prev_t[first] = self.last[q[first]]
        # 開始：一般使用或 HMR，而之前是釋放狀態
        start = (k != RESET) & ~before
        self.starts.append((q[start], t[start]))
        # 結束：HMR 在自己這一步結束；R 在上一次使用時結束（如果之前是 live）
        hmr = k == HMR
        reset_open = (k == RESET) & before
        self.ends.append((np.concatenate([q[hmr], q[reset_open]]),
                          np.concatenate([t[hmr], prev_t[reset_open]])))
        # live 中很久沒碰的空檔
        gap = (k != RESET) & before & (t - prev_t >= self.gap_threshold)
        if gap.any():
            self.gaps.append(np.stack([q[gap], prev_t[gap], t[gap]], axis=1))
        # 更新每個 qubit 的狀態（取每組最後一個事件）
        last = np.ones(len(q), dtype=bool)
        last[:-1] = q[1:] != q[:-1]
        self.open[q[last]] = after[last]
        used = k != RESET
        np.maximum.at(self.last, q[used], t[used])
        np.add.at(self.touches, q[used], 1)

    def finish(self, num_ops: int):
        """關掉還開著的區間，回傳排好的 (qubit, start, end) 陣列。"""
        still = np.flatnonzero(self.open)
        self.ends.append((still, self.last[still]))
        sq = np.concatenate([a for a, _ in self.starts])
        st = np.concatenate([b for _, b in self.starts])
        eq = np.concatenate([a for a, _ in self.ends])
        et = np.concatenate([b for _, b in self.ends])
        so = np.lexsort((st, sq))
        eo = np.lexsort((et, eq))
        assert len(so) == len(eo) and (sq[so] == eq[eo]).all(), '開始與結束對不起來'
        intervals = np.stack([sq[so], st[so], et[eo]], axis=1)
        assert (intervals[:, 2] >= intervals[:, 1]).all()
        gaps = np.concatenate(self.gaps) if self.gaps else np.zeros((0, 3), dtype=np.int64)
        return intervals, gaps


def live_curve(intervals: np.ndarray, num_ops: int):
    """由區間算出 live 數的變化點：回傳 (位置, 該位置起的 live 數)。"""
    pos = np.concatenate([intervals[:, 1], intervals[:, 2] + 1])
    delta = np.concatenate([np.ones(len(intervals), np.int64), -np.ones(len(intervals), np.int64)])
    order = np.argsort(pos, kind='stable')
    pos, delta = pos[order], delta[order]
    level = np.cumsum(delta)
    # 同一個位置有多個變化時只留最後一個
    keep = np.ones(len(pos), dtype=bool)
    keep[:-1] = pos[1:] != pos[:-1]
    return pos[keep], level[keep]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('kmb', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--chunk', type=int, default=4_000_000, help='每段幾個指令')
    parser.add_argument('--bin', type=int, default=100_000, help='時間軸每格幾個指令')
    parser.add_argument('--gap', type=int, default=2_000_000,
                        help='live 區間內超過幾個指令沒被碰就記下來')
    args = parser.parse_args()
    t0 = time.time()

    kmb = Kmb(args.kmb)
    h = kmb.header
    nq, n_ops = h['num_qubits'], h['num_ops']
    syndrome = np.zeros(nq, dtype=bool)
    num_e_bits = 0
    for name, (is_q, ids) in kmb.registers.items():
        if is_q:
            syndrome[ids] = True
        else:
            num_e_bits = max(num_e_bits, int(ids.max()) + 1)
    degree = len(next(iter(kmb.registers.values()))[1])

    nbins = (n_ops + args.bin - 1) // args.bin
    tl = {k: np.zeros(nbins, dtype=np.int64) for k in
          ('ops', 'tof', 'tof_cond', 'cx', 'q1', 'hmr', 'reset', 'bit', 'cond', 'cond_e')}
    tl['e_min'] = np.full(nbins, -1, dtype=np.int64)
    tl['e_max'] = np.full(nbins, -1, dtype=np.int64)
    types_count = Counter()
    tracker = LiveTracker(nq, args.gap)
    depth = 0
    max_depth = 0
    tof_rows = []   # (位置, 種類, q0, q1, q2, 是否條件)
    hmr_rows = []   # (位置, qubit)

    for c in kmb.chunks(args.chunk):
        t = c.types
        types_count.update(dict(zip(*np.unique(t, return_counts=True))))
        # PUSH_CONDITION 區塊深度（每個指令執行時的深度）
        d = np.cumsum((t == PUSH).astype(np.int64) - (t == POP)) + depth
        in_block = (d - (t == PUSH)) > 0
        depth = int(d[-1])
        max_depth = max(max_depth, int(d.max()))
        qb = t & QMASK
        m3, m2, m1 = qb == HAS_3Q, qb == HAS_2Q, qb == HAS_1Q
        p3, p2, p1 = c.positions(m3), c.positions(m2), c.positions(m1)
        cond3 = ((t[m3] & HAS_COND) != 0) | in_block[m3]
        tof_rows.append(np.stack([p3, t[m3].astype(np.int64), *[a.astype(np.int64) for a in c.qqq],
                                  cond3.astype(np.int64)], axis=1))
        # 時間軸
        b = (np.arange(len(t)) + c.start) // args.bin
        tl['ops'] += np.bincount(b, minlength=nbins)
        tl['tof'] += np.bincount(p3 // args.bin, minlength=nbins)
        tl['tof_cond'] += np.bincount(p3[cond3] // args.bin, minlength=nbins)
        tl['cx'] += np.bincount(p2 // args.bin, minlength=nbins)
        tl['q1'] += np.bincount(p1 // args.bin, minlength=nbins)
        t1 = t[m1]
        is_hmr = np.isin(t1, HMR_OPS)
        is_r = np.isin(t1, R_OPS)
        tl['hmr'] += np.bincount(p1[is_hmr] // args.bin, minlength=nbins)
        tl['reset'] += np.bincount(p1[is_r] // args.bin, minlength=nbins)
        tl['bit'] += np.bincount(c.positions((t & HAS_1B) != 0) // args.bin, minlength=nbins)
        pc = c.positions((t & HAS_COND) != 0)
        tl['cond'] += np.bincount(pc // args.bin, minlength=nbins)
        on_e = c.cond < num_e_bits   # 條件 bit 是 MBUC 輸入 E_j
        if on_e.any():
            be = pc[on_e] // args.bin
            j = (c.cond[on_e] // degree).astype(np.int64)
            tl['cond_e'] += np.bincount(be, minlength=nbins)
            lo = np.full(nbins, np.iinfo(np.int64).max)
            hi = np.full(nbins, -1)
            np.minimum.at(lo, be, j)
            np.maximum.at(hi, be, j)
            got = hi >= 0
            tl['e_min'][got] = np.where(tl['e_min'][got] < 0, lo[got],
                                        np.minimum(tl['e_min'][got], lo[got]))
            tl['e_max'][got] = np.maximum(tl['e_max'][got], hi[got])
        hmr_rows.append(np.stack([p1[is_hmr], c.q[is_hmr].astype(np.int64)], axis=1))
        # live 事件
        kinds1 = np.where(is_hmr, HMR, np.where(is_r, RESET, USE))
        qs = np.concatenate([*c.qqq, *c.qq, c.q]).astype(np.int64)
        ts = np.concatenate([p3, p3, p3, p2, p2, p1])
        ks = np.concatenate([np.zeros(3 * len(p3) + 2 * len(p2), np.int8),   # 2、3-qubit 閘都是一般使用
                             kinds1.astype(np.int8)])
        tracker.add(qs, ts, ks)
        print(f'  {c.start + len(t):>11,} / {n_ops:,} 指令  {time.time() - t0:5.0f}s', end='\r',
              file=sys.stderr)
    print(file=sys.stderr)

    intervals, gaps = tracker.finish(n_ops)
    pos, level = live_curve(intervals, n_ops)
    peak = int(level.max())
    at_peak = pos[level == peak]
    # 峰值持續的區段：每個變化點到下一個變化點
    nxt = np.append(pos[1:], n_ops)
    peak_spans = [(int(a), int(b)) for a, b, lv in zip(pos, nxt, level) if lv == peak]
    tof = np.concatenate(tof_rows)
    hmr = np.concatenate(hmr_rows)
    work = ~syndrome
    per_q = {
        'touches': tracker.touches,
        'intervals': np.bincount(intervals[:, 0], minlength=nq),
        'live_ops': np.bincount(intervals[:, 0], weights=intervals[:, 2] - intervals[:, 1] + 1,
                                minlength=nq).astype(np.int64),
        'syndrome': syndrome,
    }
    # 每個時間 bin 的最大 live 數
    bin_max = np.zeros(nbins, dtype=np.int64)
    seg_bin_lo = pos // args.bin
    seg_bin_hi = (nxt - 1) // args.bin
    for lo_b, hi_b, lv in zip(seg_bin_lo, seg_bin_hi, level):
        if bin_max[hi_b] < lv or bin_max[lo_b] < lv:
            bin_max[lo_b:hi_b + 1] = np.maximum(bin_max[lo_b:hi_b + 1], lv)

    names = {OP_NAMES.get(int(k), hex(int(k))): int(v) for k, v in sorted(types_count.items())}
    summary = {
        'file': str(args.kmb),
        'header': h,
        'op_counts': names,
        'syndrome_qubits': int(syndrome.sum()),
        'workspace_qubits': int(work.sum()),
        'mbuc_bits': num_e_bits,
        'max_condition_depth': max_depth,
        'toffoli_static': int(len(tof)),
        'toffoli_unconditional': int((tof[:, 5] == 0).sum()),
        'toffoli_conditional': int((tof[:, 5] == 1).sum()),
        'live_intervals': int(len(intervals)),
        'workspace_never_released': int(((per_q['intervals'] == 1) & work).sum()),
        'live_peak': peak,
        'live_peak_first_op': int(at_peak[0]),
        'live_peak_spans': peak_spans[:50],
        'live_peak_num_spans': len(peak_spans),
        'idle_gaps_over_threshold': int(len(gaps)),
        'seconds': round(time.time() - t0, 1),
        'max_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    np.savez_compressed(args.out / 'profile.npz', bin=args.bin, **{f'tl_{k}': v for k, v in tl.items()},
                        tl_live_max=bin_max, live_pos=pos, live_level=level,
                        intervals=intervals, gaps=gaps, toffoli=tof, hmr=hmr,
                        **{f'q_{k}': v for k, v in per_q.items()})
    print(json.dumps({k: v for k, v in summary.items() if k != 'live_peak_spans'},
                     indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
