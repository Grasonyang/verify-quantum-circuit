"""看 dqi 解碼器中途的狀態，定位 B 類失敗（issue #69）。讀 dqi_replay.py --dump-at 存的 state_dumps.npz。

子命令（都要 --registers <workdir>/registers.kmb 來知道 70 個症狀暫存器各是哪 12 個 qubit）：

  family <dumps.npz> [--fams 0,1] [--lo A --hi B]
      輸入是 dqi_bfix_shots.py family 造的（每個 batch 一個家族：同位置、隨機值）。
      每個切點印每個暫存器在家族裡的狀態：Z = 256 發全 0、C = 256 發相同且非 0（只跟位置有關）、
      v = 隨值變動、m = 12 個 bit 有的固定有的變動（這時資料沒有對齊暫存器）。樣式有變才印。
  sigma <shots.npz> <dumps.npz> --cut T [--all]
      錯誤定位多項式 Λ(x) = Π(1 + X_j x) 的係數 σ_k，有幾個 bit 是切點 T 狀態的 GF(2) 仿射函數。
      12 表示 σ_k 以線性編碼存在狀態裡。輸入要同一個 weight、發數比狀態的自由度多（建議 ≥ 2048）。
  pop <dumps.npz> --cut T
      族群統計：各暫存器為 0 的發數（正常是每 4096 發 1 次），與同一步兩個暫存器 (2k, 2k+1) 同時為 0 的發。
  classify <shots.npz> <replay 輸出資料夾> [--lo A]
      輸入是 dqi_bfix_shots.py classify 造的。每個失敗輸入：同位置換值後是否仍全部失敗（只跟位置有關），
      以及各切點上比同 weight 參考發「多出來」或「少掉」的全 0 暫存器。
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path

import numpy as np

from dqi_bfix_lib import ALOG, ORD, Dumps, Span, gf_mul, pack_cols, reg_values, register_map


def cmd_family(args, reg, anc) -> None:
    d = Dumps(args.dumps)
    fams = [int(x) for x in args.fams.split(',')] if args.fams else d.batches
    prev = None
    for cut in d.cuts:
        if not args.lo <= cut <= args.hi:
            continue
        lines = []
        for b in fams:
            s = d.bits(b, cut).sum(axis=1)
            line = ''
            for r in reg:
                x = s[r]
                fixed = (x == 0) | (x == 256)
                line += 'Z' if (x == 0).all() else 'C' if fixed.all() else 'v' if (~fixed).sum() >= 8 else 'm'
            lines.append(' '.join(line[k:k + 10] for k in range(0, 70, 10)) + f' anc0={int((s[anc] == 0).sum())}')
        if lines != prev:
            print(cut)
            for b, line in zip(fams, lines):
                print(f'  fam{b} {line}')
        prev = lines


def cmd_sigma(args, reg, anc) -> None:
    shots = np.load(args.shots); d = Dumps(args.dumps)
    st = d.all_shots(args.cut); n = st.shape[0]
    pos = shots['err_pos'][:n]
    w = int((pos[0] >= 0).sum())
    assert ((pos >= 0).sum(axis=1) == w).all(), '輸入要同一個 weight'
    sig = np.zeros((n, w + 1), dtype=np.int64); sig[:, 0] = 1
    for j in range(w):                                    # 乘上 (1 + X_j x)
        sig[:, 1:] ^= gf_mul(sig[:, :-1], ALOG[pos[:, j] % ORD][:, None])
    sp = Span(); sp.add((1 << n) - 1)
    for v in pack_cols(st):
        sp.add(v)
    print(f'切點 {args.cut}：{n} 發，狀態的仿射秩 {sp.rank}')
    hits = []
    for k in range(1, w + 1):
        bits = ((sig[:, k][:, None] >> np.arange(12)) & 1).astype(np.uint8)
        hits.append(sum(sp.contains(c)[0] for c in pack_cols(bits)))
    print('σ_k 落在狀態仿射空間內的 bit 數（k=1..w）：', hits)


def cmd_pop(args, reg, anc) -> None:
    d = Dumps(args.dumps)
    vals = np.concatenate([reg_values(d.bits(b, args.cut), reg) for b in d.batches])
    z = vals == 0
    print(f'{len(vals)} 發；各暫存器為 0 的發數：', ' '.join(f'{i}:{c}' for i, c in enumerate(z.sum(axis=0))))
    pair = z[:, 0::2] & z[:, 1::2]
    always = pair.all(axis=0)
    print('每發都為 0 的 (2k,2k+1) 對：', [2 * int(k) for k in np.flatnonzero(always)])
    hit = np.flatnonzero(pair[:, ~always].any(axis=1))
    print(f'另有同一對 (2k,2k+1) 同時為 0 的發：{len(hit)}', hit[:20].tolist())


def cmd_classify(args, reg, anc) -> None:
    tags = [str(t) for t in np.load(args.shots)['tags']]
    status = np.load(Path(args.dumps) / 'shot_status.npy').reshape(-1)
    d = Dumps(Path(args.dumps) / 'state_dumps.npz')
    regidx = np.array(reg)

    def zeros_at(idx):
        b, s = divmod(idx, 256)
        return {c: frozenset(np.flatnonzero(~d.bits(b, c)[:, s][regidx].any(axis=1)).tolist()) for c in d.cuts}

    ref = {int(t[5:]): zeros_at(i) for i, t in enumerate(tags) if t.startswith('REF:w')}
    groups = collections.OrderedDict()
    for i, t in enumerate(tags):
        if t.startswith('F'):
            groups.setdefault(t.split(':')[0], []).append(i)
    for g, idxs in groups.items():
        w = int(tags[idxs[0]].split(':')[1][1:])
        nfail = int((status[idxs[1:]] != 0).sum())
        kind = '只跟位置有關' if nfail == len(idxs) - 1 else '跟值有關' if nfail == 0 else f'混合({nfail}/{len(idxs) - 1})'
        z = zeros_at(idxs[0])
        ev = []
        for c in d.cuts:
            if c < args.lo or c > args.hi:
                continue
            extra = sorted(z[c] - ref[w][c]); missing = sorted(ref[w][c] - z[c])
            if extra or missing:
                ev.append(f'{c}:+{extra}' + (f'-{missing}' if missing else ''))
        print(f'{g} w{w} 原樣{"失敗" if status[idxs[0]] else "通過"} {kind} | ' + ' '.join(ev[:args.max_events]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['family', 'sigma', 'pop', 'classify'])
    ap.add_argument('paths', nargs='+', type=Path)
    ap.add_argument('--registers', type=Path, required=True)
    ap.add_argument('--fams', default='')
    ap.add_argument('--cut', type=int)
    ap.add_argument('--lo', type=int, default=0)
    ap.add_argument('--hi', type=int, default=10 ** 12)
    ap.add_argument('--max-events', type=int, default=10)
    args = ap.parse_args()
    reg, anc = register_map(args.registers)
    if args.cmd in ('sigma', 'classify'):
        args.shots, args.dumps = args.paths
    else:
        (args.dumps,) = args.paths
    {'family': cmd_family, 'sigma': cmd_sigma, 'pop': cmd_pop, 'classify': cmd_classify}[args.cmd](args, reg, anc)


if __name__ == '__main__':
    main()
