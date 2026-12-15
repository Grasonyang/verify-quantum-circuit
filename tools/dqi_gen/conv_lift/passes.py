"""把原子序列整理成「趟」（pass）：一趟 = 連續的 m12，其中一邊的運算元都落在同一個小空間（≤ 24 維，
也就是同一個 1～2 個字的乘數），另一邊每次換一個字。這就是「多項式 × 一次式」在求值座標下的逐點乘法。
連續 11 個 GF(16) 乘法併成一個 m24（GF(2^24) 乘法，99 T）。其他不規則的原子照項數列出。

用法：python passes.py <terms.pkl|.kmx> [--max-line N]     （輸出每趟一列：起始行、種類、次數、T、乘數空間維度）
"""
import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atoms import KIND, lift, split  # noqa: E402
from gf2 import Basis, rank, span_key  # noqa: E402


def classify(g):
    da, db = rank([t[2] for t in g]), rank([t[3] for t in g])
    return KIND.get((len(g), da, db), f'?{len(g)}/{da}/{db}')


def passes(terms):
    atoms = [(classify(g), g) for g in split(terms)]
    out, i = [], 0
    while i < len(atoms):
        k, g = atoms[i]
        if k == 'm4':
            j = i
            while j < len(atoms) and atoms[j][0] == 'm4' and j - i < 11:
                j += 1
            if j - i == 11:
                ts = [t for _, gg in atoms[i:j] for t in gg]
                out.append(dict(kind='m24', line=g[0][0], n=1, T=99, A=span_key([t[2] for t in ts]),
                                B=span_key([t[3] for t in ts]), C=span_key([t[4] for t in ts])))
            else:
                out.append(dict(kind=f'm4x{j - i}', line=g[0][0], n=1, T=9 * (j - i)))
            i = j
            continue
        if k in ('m12', 'm6'):
            # 往後收同種原子，只要 A 聯集或 B 聯集仍 ≤ lim 維（共用的乘數）
            lim = 24 if k == 'm12' else 12
            ba, bb, j = Basis(), Basis(), i
            while j < len(atoms) and atoms[j][0] == k:
                ta, tb = Basis(), Basis()
                ta.piv, ta.n = dict(ba.piv), ba.n
                tb.piv, tb.n = dict(bb.piv), bb.n
                for t in atoms[j][1]:
                    ta.add(t[2])
                    tb.add(t[3])
                if j > i and len(ta) > lim and len(tb) > lim:
                    break
                ba, bb = ta, tb
                j += 1
            n = j - i
            out.append(dict(kind=k, line=g[0][0], n=n, T=len(g) * n, dA=len(ba), dB=len(bb),
                            A=span_key([t[2] for _, gg in atoms[i:j] for t in gg]) if len(ba) <= lim else None,
                            B=span_key([t[3] for _, gg in atoms[i:j] for t in gg]) if len(bb) <= lim else None))
            i = j
            continue
        out.append(dict(kind=k, line=g[0][0], n=1, T=len(g)))
        i += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src', type=Path)
    ap.add_argument('--max-line', type=int, default=0)
    ap.add_argument('--min-line', type=int, default=0)
    ap.add_argument('--nq', type=int, default=900)
    a = ap.parse_args()
    terms = pickle.load(open(a.src, 'rb'))[0] if a.src.suffix == '.pkl' else lift(a.src, a.nq)
    terms = [t for t in terms if t[0] >= a.min_line and (not a.max_line or t[0] < a.max_line)]
    ids = {}
    cum = 0
    for p in passes(terms):
        cum += p['T']
        tag = ''
        for side in 'AB':
            if p.get(side) is not None and p['kind'] in ('m12', 'm6', 'm24'):
                tag += f' {side}#{ids.setdefault(p[side], len(ids))}'
        dims = f" dA={p['dA']} dB={p['dB']}" if 'dA' in p else ''
        print(f"{p['line']:9d} {p['kind']:12s} x{p['n']:<3d} T={p['T']:5d} cum={cum:6d}{dims}{tag}")


if __name__ == '__main__':
    main()
