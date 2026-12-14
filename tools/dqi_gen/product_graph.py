"""把一段 .kmx 的 Toffoli 還原成「字級」的乘法序列：哪兩個 12 位元的字相乘、加到哪個字。

原理（沿用研究階段的 lifter 作法）：CX／SWAP 只是換座標，所以追一個線性座標系 phys = L·v；
每個 CCX 是一個 rank-one 項 (A 形式, B 形式) → 加到 v 的某些分量。GF(2^12) 的乘法是 42 個這種項，
同一個乘法的 42 個 A 形式張成一個 12 維子空間（＝被乘的那個字），B、輸出也一樣。
把子空間編號，就得到「字 a × 字 b → 字 c」的序列，可以看出演算法的形狀（三角形、Euclid 步驟…）。

輸入：研究階段 terms.py 的 pickle（terms, hmr, row, col），或直接給 .kmx（會現算）。
用法：python tools/dqi_gen/product_graph.py <terms.pkl 或 .kmx> [--first N] [--last N] [--out x.json]
"""
import argparse
import collections
import json
import pickle
import sys
from pathlib import Path


def lift(path, nq=900):
    """讀 .kmx，回傳每個 CCX 的 (行號, A 形式, B 形式, 輸出遮罩, 條件深度)。"""
    row = [1 << i for i in range(nq)]
    col = [1 << i for i in range(nq)]
    terms, depth = [], 0
    with open(path, 'rb') as f:
        for ln, line in enumerate(f):
            c = line[0]
            if c == 67:
                p = line.split()
                op = p[0]
                if op == b'CX':
                    a, b = int(p[1][1:]), int(p[2][1:])
                    row[b] ^= row[a]
                    col[a] ^= col[b]
                elif op == b'CCX':
                    a, b, t = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
                    terms.append((ln, 0, row[a], row[b], col[t], depth, t))
                elif op == b'CCZ':
                    a, b, t = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
                    terms.append((ln, 1, row[a], row[b], row[t], depth, t))
            elif c == 83:
                p = line.split()
                a, b = int(p[1][1:]), int(p[2][1:])
                row[a], row[b] = row[b], row[a]
                col[a], col[b] = col[b], col[a]
            elif c == 80:
                depth += 1 if line.startswith(b'PUSH') else (-1 if line.startswith(b'POP') else 0)
    return terms


def span(vecs):
    """GF(2) 消去，回傳化簡後的基底（tuple，可當 dict 的 key）。"""
    basis = {}
    for v in vecs:
        while v:
            h = v.bit_length() - 1
            if h in basis:
                v ^= basis[h]
            else:
                basis[h] = v
                break
    # 化成最簡列梯形，子空間相同 ⇔ tuple 相同
    keys = sorted(basis, reverse=True)
    for i, h in enumerate(keys):
        for h2 in keys[:i]:
            if basis[h2] >> h & 1:
                basis[h2] ^= basis[h]
    return tuple(basis[h] for h in keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src', type=Path)
    ap.add_argument('--first', type=int, default=0, help='從第幾個 Toffoli 開始')
    ap.add_argument('--last', type=int, default=0, help='到第幾個 Toffoli 為止（0 = 全部）')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--show', type=int, default=60)
    a = ap.parse_args()
    if a.src.suffix == '.pkl':
        terms = pickle.load(open(a.src, 'rb'))[0]
    else:
        terms = lift(a.src)
    terms = terms[a.first:a.last or len(terms)]
    print(f'{len(terms)} 個 Toffoli 項')

    # 切成乘法：連續的項，A 形式的張成維度一超過 12 就換下一組
    groups, cur = [], []
    sa = {}
    def dim_after(basis, v):
        while v:
            h = v.bit_length() - 1
            if h in basis:
                v ^= basis[h]
            else:
                basis[h] = v
                return True
        return False
    ba, bb = {}, {}
    for t in terms:
        ta, tb = dict(ba), dict(bb)
        dim_after(ta, t[2])
        dim_after(tb, t[3])
        if cur and (len(ta) > 12 or len(tb) > 12 or t[1] != cur[0][1]):
            groups.append(cur)
            cur, ba, bb = [], {}, {}
            dim_after(ba, t[2])
            dim_after(bb, t[3])
        else:
            ba, bb = ta, tb
        cur.append(t)
    if cur:
        groups.append(cur)
    sizes = collections.Counter(len(g) for g in groups)
    print('乘法組數', len(groups), '；每組 Toffoli 數分佈', sizes.most_common(8))

    ids = {}
    def wid(vecs):
        s = span(vecs)
        if s not in ids:
            ids[s] = len(ids)
        return ids[s], len(s)
    seq = []
    for g in groups:
        A, da = wid([t[2] for t in g])
        B, db = wid([t[3] for t in g])
        C, dc = wid([t[4] for t in g])
        seq.append(dict(line=g[0][0], n=len(g), A=A, dA=da, B=B, dB=db, C=C, dC=dc, kind=g[0][1], cond=g[0][5]))
    print('不同的子空間數', len(ids))
    for s in seq[:a.show]:
        print(s)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(seq))


if __name__ == '__main__':
    main()
