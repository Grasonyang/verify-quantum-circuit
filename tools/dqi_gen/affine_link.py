"""檢查兩個電路在各自某個切點的狀態，是不是只差一個 GF(2) 仿射變換（＝可以用 CX／X 免費接起來）。

輸入：兩次 dqi_replay.py --shots-npz（同一批輸入）--dump-at 的 state_dumps.npz。
作法：把每發的狀態排成列。r1 = rank([1|A])、r3 = rank([1|B])、r2 = rank([1|A|B])。
  r2 − r1 = B 裡「不能由 A 的位元仿射算出」的維度；r2 − r3 = A 不能由 B 算出的維度。兩者都是 0 才是仿射同構。
  對照組：樣本數要比 r1、r3 大很多才有鑑別力（2,048 發對 841 維夠用）。
用法：python tools/dqi_gen/affine_link.py <A/state_dumps.npz> <B/state_dumps.npz> [--a-cuts ...] [--b-cuts ...]
"""
import argparse
import itertools

import numpy as np


def load(path):
    z = np.load(path)
    cuts = sorted({k.split('_at')[1] for k in z.files}, key=int)
    batches = sorted({int(k.split('_at')[0][1:]) for k in z.files})
    out = {}
    for c in cuts:
        # 每批是 packbits((qubit, shot))；接成 (shot, qubit)
        m = np.concatenate([np.unpackbits(z[f'b{b}_at{c}'], axis=1)[:, :256] for b in batches], axis=1)
        out[int(c)] = m.T.astype(np.uint8)
    return out


def rows_to_ints(m):
    return [int.from_bytes(np.packbits(r).tobytes(), 'big') for r in m]


def rank(rows):
    basis = {}
    for v in rows:
        while v:
            h = v.bit_length() - 1
            if h in basis:
                v ^= basis[h]
            else:
                basis[h] = v
                break
    return len(basis)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--a-cuts', default='')
    ap.add_argument('--b-cuts', default='')
    ap.add_argument('--weights-npz', default='', help='shots npz；給了就另外按 weight 分組檢查')
    ap.add_argument('--min-shots', type=int, default=900)
    a = ap.parse_args()
    A, B = load(a.a), load(a.b)
    ac = [int(x) for x in a.a_cuts.split(',') if x] or sorted(A)
    bc = [int(x) for x in a.b_cuts.split(',') if x] or sorted(B)
    groups = {'all': None}
    if a.weights_npz:
        w = (np.load(a.weights_npz)['err_pos'] >= 0).sum(axis=1)
        for k in np.unique(w):
            if (w == k).sum() >= a.min_shots:
                groups[f'w{k}'] = np.flatnonzero(w == k)
    for g, idx in groups.items():
        print(f'== 組 {g}（{len(idx) if idx is not None else len(next(iter(A.values())))} 發）')
        print(f"{'A 切點':>11s} {'B 切點':>11s} {'r(A)':>5s} {'r(B)':>5s} {'r(A|B)':>7s} {'B不由A':>7s} {'A不由B':>7s}")
        for x, y in itertools.product(ac, bc):
            ma, mb = A[x], B[y]
            if idx is not None:
                ma, mb = ma[idx], mb[idx]
            one = np.ones((len(ma), 1), np.uint8)
            r1 = rank(rows_to_ints(np.hstack([one, ma])))
            r3 = rank(rows_to_ints(np.hstack([one, mb])))
            r2 = rank(rows_to_ints(np.hstack([one, ma, mb])))
            print(f'{x:11d} {y:11d} {r1:5d} {r3:5d} {r2:7d} {r2 - r1:7d} {r2 - r3:7d}')


if __name__ == '__main__':
    main()
