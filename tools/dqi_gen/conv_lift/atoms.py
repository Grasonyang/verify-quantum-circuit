"""把一段 .kmx 的 Toffoli 切成「原子乘法」：GF(4)/GF(8)/GF(16)/GF(64)/GF(2^12) 的雙線性核。

和 ../product_graph.py 的差別：那邊用「A 形式張成超過 12 維就切」，會把三個 GF(16) 乘法黏成一個 27 項的假乘法。
這裡照核的形狀切：每個核先出現幾個「新的」形式（I），最後是一串「舊形式的和」（D）；
連續兩個以上的 D 之後又出現 I，就是下一個核的開始。切完再用 (項數, A 維度, B 維度) 分類。

輸入：研究階段 terms.py 的 pickle（terms, hmr, row, col）或 .kmx；輸出：JSON（每個原子一列）。
用法：python atoms.py <terms.pkl|.kmx> --out atoms.json [--max-line N] [--nq 900]
"""
import argparse
import collections
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gf2 import Basis, span_key  # noqa: E402

KIND = {(3, 2, 2): 'm2', (6, 3, 3): 'm3', (9, 4, 4): 'm4', (15, 6, 6): 'm6', (18, 6, 6): 'm6k', (42, 12, 12): 'm12'}


def lift(path, nq=900):
    """讀 .kmx，回傳每個 CCX/CCZ 的 (行號, 種類, A 形式, B 形式, 輸出遮罩, 條件深度, 目標)。"""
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


def split(terms):
    """照 I/D 形狀切成原子（terms 的 list）。"""
    atoms, cur = [], []
    A, B = Basis(), Basis()
    drun = 0
    for t in terms:
        ia = A.reduce(t[2])[0] != 0
        ib = B.reduce(t[3])[0] != 0
        new = ia or ib
        if cur and ((new and drun >= 2) or t[1] != cur[0][1] or t[5] != cur[0][5]):
            atoms.append(cur)
            cur, A, B, drun = [], Basis(), Basis(), 0
        A.add(t[2])
        B.add(t[3])
        new = ia or ib or not cur
        drun = 0 if new else drun + 1
        cur.append(t)
    if cur:
        atoms.append(cur)
    return atoms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src', type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--max-line', type=int, default=0)
    ap.add_argument('--nq', type=int, default=900)
    a = ap.parse_args()
    terms = pickle.load(open(a.src, 'rb'))[0] if a.src.suffix == '.pkl' else lift(a.src, a.nq)
    if a.max_line:
        terms = [t for t in terms if t[0] < a.max_line]
    atoms = split(terms)
    ids = {}

    def wid(vs):
        k = span_key(vs)
        if k not in ids:
            ids[k] = len(ids)
        return ids[k], len(k)
    out = []
    hist = collections.Counter()
    for g in atoms:
        A, da = wid([t[2] for t in g])
        B, db = wid([t[3] for t in g])
        C, dc = wid([t[4] for t in g])
        kind = KIND.get((len(g), da, db), f'?{len(g)}/{da}/{db}')
        hist[(kind, dc)] += len(g)
        out.append(dict(line=g[0][0], end=g[-1][0], n=len(g), kind=kind, A=A, dA=da, B=B, dB=db, C=C, dC=dc,
                        ccz=g[0][1], cond=g[0][5]))
    print('原子數', len(out), '；Toffoli', sum(o['n'] for o in out))
    for (k, dc), v in sorted(hist.items(), key=lambda kv: -kv[1])[:40]:
        print(f'  {k:12s} dC={dc:2d}  T={v}')
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out))


if __name__ == '__main__':
    main()
