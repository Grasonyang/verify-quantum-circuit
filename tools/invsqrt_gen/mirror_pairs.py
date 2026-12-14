"""找出一份 invsqrt 電路裡「正向某一點」和「反算某一點」狀態相同的配對，再看指定的 x 在哪一對開始對不上。

做法：拿一批正常的 x（預設 96 個，x > 255）逐條指令模擬，每條指令之後把整批狀態（扣掉 --ignore 的線）
做成雜湊；同一個雜湊在電路前半與後半各出現一次，就是一對鏡像點（正向算到這裡 = 反算退到這裡）。
然後對 --probe 的 x 檢查每一對：反算由後往前看，第一個對不上的配對就是鏡像壞掉的位置。

用法：
  uv run python tools/invsqrt_gen/mirror_pairs.py out/invsqrt_gen/div2-t18hi.kmb --probe 7,9,119 [--ignore 28,30,32,33]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import kickmix as km
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simlib import MAX_X, NQ, load, read_all, start  # noqa: E402


def trace(ops, xs, keep, seed=9):
    """每條指令之後的狀態（只留 keep 的線）：回傳 (len(ops)+1, len(keep), len(xs)) 的 bool。"""
    sim = start(xs, seed)
    out = np.zeros((len(ops) + 1, len(keep), len(xs)), dtype=bool)
    out[0] = read_all(sim)[keep]
    depth = 0
    buf = []
    for i, s in enumerate(ops):
        # 條件區塊要整塊一起送
        buf.append(s)
        if s.startswith('PUSH_CONDITION'):
            depth += 1
        elif s.startswith('POP_CONDITION'):
            depth -= 1
        if depth == 0:
            sim.do(km.Circuit('\n'.join(buf)))
            buf = []
            out[i + 1] = read_all(sim)[keep]
        else:
            out[i + 1] = out[i]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('circuit')
    ap.add_argument('--probe', default='7', help='要檢查的 x（逗號分隔）')
    ap.add_argument('--ignore', default='', help='比對時不看的線（逗號分隔）')
    ap.add_argument('--n', type=int, default=96)
    args = ap.parse_args()
    _, ops = load(args.circuit)
    ignore = {int(v) for v in args.ignore.split(',') if v}
    keep = [q for q in range(NQ) if q not in ignore]
    rng = np.random.default_rng(4)
    good = np.concatenate([rng.integers(256, MAX_X + 1, args.n - 32), rng.integers(256, 70000, 32)]).astype(np.uint64)
    probe = np.array([int(v) for v in args.probe.split(',')], dtype=np.uint64)
    tg = trace(ops, good, keep)
    tp = trace(ops, probe, keep)
    h = [hashlib.blake2b(np.packbits(tg[i]).tobytes(), digest_size=12).digest() for i in range(len(ops) + 1)]
    first, last = {}, {}
    for i, v in enumerate(h):
        first.setdefault(v, i)
        last[v] = i
    half = len(ops) // 3
    pairs = sorted((first[v], last[v]) for v in first if last[v] - first[v] > 2000 and first[v] < last[v])
    # 只留嵌套的配對（p 越大 q 越小）
    nest = []
    for p, q in pairs:
        while nest and nest[-1][1] <= q:
            nest.pop()
        nest.append((p, q))
    print(f'指令 {len(ops)} 條；鏡像配對 {len(nest)} 個（正向點 {nest[0][0]}..{nest[-1][0]}，反算點 {nest[-1][1]}..{nest[0][1]}）')
    for j, x in enumerate(probe):
        ok = np.array([(tp[p][:, j] == tp[q][:, j]).all() for p, q in nest])
        # 反算是由內往外退：nest 由後往前看
        bad = np.flatnonzero(~ok)
        if not len(bad):
            print(f'x={x}：每一對都對得上')
            continue
        inner = bad[-1]     # 最內層（最早發生）的不一致
        p, q = nest[inner]
        nxt = nest[inner + 1] if inner + 1 < len(nest) else None
        d = [keep[w] for w in np.flatnonzero(tp[p][:, j] != tp[q][:, j])]
        print(f'x={x}：對不上的配對 {len(bad)}／{len(nest)}；最內層對不上的是 正向 {p} ↔ 反算 {q}（不同的線 {d}）；'
              f'再往內一對 {nxt} 還對得上')
        k = 0
        for i in bad[::-1][:6]:
            p, q = nest[i]
            d = [keep[w] for w in np.flatnonzero(tp[p][:, j] != tp[q][:, j])]
            print(f'     正向 {p:6} ↔ 反算 {q:6}  不同的線 {d}')


if __name__ == '__main__':
    main()
