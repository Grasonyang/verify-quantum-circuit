"""「跳過中段」實驗：判斷 dqi 的失敗出在哪一大段（issue #69）。記憶體 ≤ 4 GiB。

解碼器是「正向算 → 掃描加相位 → 反向還原」。正向某個乾淨的切點 A（ancilla 全 0）在反向段有個對應的切點 B，
兩點的狀態只差一個固定的 GF(2) 仿射映射 L（每個 weight 一個）。做法：

1. 用同 weight 的正常輸入（--train）跑完整電路，從 A、B 兩點的狀態解出 L。
2. 要測的輸入（--test）只正向跑到 A，把狀態換成 L(狀態)，直接從 B 跑完反向段。
3. 若輸出等於原本的症狀、ancilla 全 0，表示 A 以前與 B 以後這兩段對這個輸入是對的，失敗出在中段。

4b572141 上已知的一組：A = 29,788,218（key equation 的 chain 剛做完）、B = 52,880,000
（d856de9b 要各加 62,263,856）。L 會隨「chain 實際用了幾步」而不同，所以失敗輸入要把每個 weight 的 L 都試一次。

用法（--segdir 是 dqi_replay.py 用 --extra-cuts A,B 跑過的 workdir）：
    python tools/dqi_bfix_skipmid.py --segdir <workdir> --train w32.npz --test cls.npz --a 29788218 --b 52880000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import kickmix as km

from dqi_bfix_lib import NQ, SPEC, Span, pack_cols, ver


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--segdir', type=Path, required=True)
    ap.add_argument('--train', type=Path, required=True)
    ap.add_argument('--test', type=Path, required=True)
    ap.add_argument('--a', type=int, required=True)
    ap.add_argument('--b', type=int, required=True)
    ap.add_argument('--only', default='', help='只印 tag 含這個字串的發')
    args = ap.parse_args()

    cuts = json.loads((args.segdir / 'manifest.json').read_text())['cuts']
    ia, ib = cuts.index(args.a), cuts.index(args.b)
    registers = km.Circuit.from_file(str(args.segdir / 'registers.kmb'))
    syn_q, mbuc_b, _ = ver.validate_registers(registers, SPEC)
    syn_arr, mbuc_arr = km.array(syn_q), km.array(mbuc_b)
    all_q = km.array([km.q(k) for k in range(NQ)])
    syn_set = set(syn_q)
    anc = np.array([k for k in range(NQ) if km.q(k) not in syn_set])

    def seg(k):
        return km.Circuit.from_file(str(args.segdir / f'seg{k:04d}.kmb'), format='kmb')

    def new_sim(d, b):
        sl = slice(256 * b, 256 * (b + 1))
        sim = km.Simulator(batch_size=256, debug_print=False, counting_operations=False, seed=1 + b)
        sim.use_same_registers_as(registers)
        sin = ver.to_bits(d['syndromes'][sl], SPEC.degree)
        sim.write_across_shots(syn_arr, sin)
        sim.write_across_shots(mbuc_arr, ver.to_bits(d['mbuc'][sl], SPEC.degree))
        return sim, sin

    # 1. 學 L
    tr = np.load(args.train)
    sims = [new_sim(tr, b)[0] for b in range(len(tr['phases']) // 256)]
    xa = None
    for k in range(ib):
        c = seg(k)
        for s in sims:
            s.do(c)
        if k + 1 == ia:
            xa = np.concatenate([s.read_across_shots(all_q) for s in sims], axis=1).T
    xb = np.concatenate([s.read_across_shots(all_q) for s in sims], axis=1).T
    del sims
    n = xa.shape[0]
    live = np.flatnonzero(xa.any(axis=0))
    sp = Span(); sp.add((1 << n) - 1)
    for v in pack_cols(xa[:, live]):
        sp.add(v)
    lmat = np.zeros((NQ, len(live)), dtype=np.uint8); lconst = np.zeros(NQ, dtype=np.uint8); bad = 0
    for q, v in enumerate(pack_cols(xb)):
        ok, combo = sp.contains(v)
        if not ok:
            bad += 1
            continue
        lconst[q] = combo & 1
        combo >>= 1
        idx = 0
        while combo:
            lmat[q, idx] = combo & 1
            combo >>= 1; idx += 1
    print(f'訓練 {n} 發，A 的狀態仿射秩 {sp.rank}；B 有 {bad} 個 qubit 不是 A 的仿射函數（要是 0 才可信）',
          file=sys.stderr)

    # 2. 測試
    te = np.load(args.test)
    tags = [str(t) for t in te['tags']] if 'tags' in te else [''] * len(te['phases'])
    for b in range(len(te['phases']) // 256):
        sim, sin = new_sim(te, b)
        for k in range(ia):
            sim.do(seg(k))
        x = sim.read_across_shots(all_q)
        y = ((lmat.astype(np.int64) @ x[live].astype(np.int64)) & 1).astype(np.uint8) ^ lconst[:, None]
        sim.write_across_shots(all_q, y.astype(bool))
        for k in range(ib, len(cuts) - 1):
            sim.do(seg(k))
        ok = ~(sim.read_across_shots(syn_arr) ^ sin).any(axis=0) & ~sim.read_across_shots(all_q)[anc].any(axis=0)
        for s in range(256):
            t = tags[b * 256 + s]
            if args.only in t:
                print(b * 256 + s, t, '還原成功' if ok[s] else '沒有還原')


if __name__ == '__main__':
    main()
