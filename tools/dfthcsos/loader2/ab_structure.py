"""量公開 wired loader 在乾淨欄上的結構：它的乘積分成兩段（A 段撐滿、B 段只寫進一個 11 維的輸出子空間）。

用法：
    uv run python tools/dfthcsos/loader2/ab_structure.py --k 14

名詞（都在乾淨欄上、模掉 bank 函數與 low 函數之後）：
  每個 bank 的目標是一個 r × 12 的矩陣 M_b（r 個獨立輸出、12 維 low）。
  一個乘積 = 扇出樣式 c（r 維）⊗ 平面 span{x, y}（12 維裡的兩個向量），bank 係數自由。
  S = 所有 c⊗x、c⊗y 張成的空間；loader 正確 ⟺ 每個 M_b 都在 S 裡。
  E = S 的正交補；乘積 (c, x, y) 合法 ⟺ 對 E 裡每個 Λ 都有 c^T Λ x = c^T Λ y = 0。

印出：
  * 依電路順序加乘積時，S 的維度與「還沒蓋住的 M_b 維度」：前約 72 個乘積完全不蓋（只長大），
    之後每個乘積蓋 2 維；
  * E 的維度、E 裡低秩元素的欄空間 U1（12 維）；
  * 垂直於 U1 的 c 有哪些：就是後面那一段（B 段）的乘積。
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
from clean12 import find_junk, public_features, rank  # noqa: E402
from replay import PUBLIC, WORDQ, batch_bits, load_words, replay  # noqa: E402


def rref(M):
    M = np.array(M, dtype=np.uint8).copy()
    r, piv = 0, []
    for c in range(M.shape[1]):
        p = np.nonzero(M[r:, c])[0]
        if len(p) == 0:
            continue
        p = p[0] + r
        if p != r:
            M[[r, p]] = M[[p, r]]
        o = np.nonzero(M[:, c])[0]
        o = o[o != r]
        M[o] ^= M[r]
        piv.append(c)
        r += 1
        if r == M.shape[0]:
            break
    return M[:r], piv


def nullspace(M):
    """M 的右零空間的一組基底（列向量）。"""
    M = np.array(M, dtype=np.uint8)
    n = M.shape[1]
    R, piv = rref(M)
    out = []
    for f in [c for c in range(n) if c not in piv]:
        v = np.zeros(n, np.uint8)
        v[f] = 1
        for i, pc in enumerate(piv):
            if R[i, f]:
                v[pc] = 1
        out.append(v)
    return np.array(out).reshape(-1, n)


def solve(basis, targets):
    """targets 寫成 basis（獨立列）的組合，回傳係數。"""
    m = basis.shape[0]
    A = np.concatenate([basis.T.astype(np.uint8), targets.T.astype(np.uint8)], axis=1)
    r = 0
    for c in range(m):
        p = np.nonzero(A[r:, c])[0]
        p = p[0] + r
        if p != r:
            A[[r, p]] = A[[p, r]]
        o = np.nonzero(A[:, c])[0]
        o = o[o != r]
        A[o] ^= A[r]
        r += 1
    assert not A[m:, m:].any(), "目標不在 span 裡"
    return A[:m, m:].T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=14)
    a = ap.parse_args()
    words = load_words()
    na = words.shape[0]
    addr = np.arange(na)
    bank, low = addr >> 4, addr & 15
    k = a.k
    rp = replay(PUBLIC / f"angle_k_{k}.kmb", words, k)
    prods = [e for e in rp["events"] if e[0] == "CCX" and e[3] in WORDQ]
    F, _ = public_features(k, words)
    Fb, _ = rref(F)
    m = len(Fb)
    _, junk, _ = find_junk(F, na)
    clean = [l for l in range(16) if l not in junk]
    delta = batch_bits(words, k) ^ batch_bits(words, k - 1)
    f1 = np.array([e[4] for e in prods])
    f2 = np.array([e[5] for e in prods])
    P = f1 & f2
    co = solve(np.concatenate([Fb.astype(bool), P]), delta)[:, m:]  # 35 × 乘積數：每個乘積扇出到哪些 delta 位元

    # 每個 delta 位元在乾淨欄上的矩陣（bank 1..75 × 12）
    allm = []
    for f in delta:
        M = np.zeros((77, 16), np.uint8)
        M[bank, low] = f
        C = M[:, clean]
        allm.append((C ^ C[:, :1] ^ C[:1, :] ^ C[0, 0])[1:76, 1:])
    allm = np.array(allm)
    flat = allm.reshape(35, -1)
    keep, cur = [], np.zeros((0, flat.shape[1]), np.uint8)
    for i in range(35):
        t = np.concatenate([cur, flat[i:i + 1]])
        if rank(t) > len(keep):
            keep.append(i)
            cur = t
    r = len(keep)

    def lowpart(f):
        M = np.zeros((77, 16), np.uint8)
        M[bank, low] = f
        D = M[:76][:, clean] ^ M[:76][:, [clean[0]]]
        assert (D == D[0]).all(), "因子在乾淨欄上不是 bank + low"
        return D[0][1:]

    X = np.array([lowpart(f) for f in f1])
    Y = np.array([lowpart(f) for f in f2])
    cK = co[keep]
    R = np.array([allm[keep][:, b, :].reshape(-1) for b in range(75)])
    print(f"k={k} 雜項欄 {junk}，獨立輸出 r={r}，乘積 {len(P)}，R 的維度 {rank(R)}，空間 {r}×12={r * 12}")
    D, seq = [], []
    for i in range(len(P)):
        D.append(np.kron(cK[:, i], X[i]))
        D.append(np.kron(cK[:, i], Y[i]))
        if i % 6 == 5 or i == len(P) - 1:
            S = np.array(D)
            rs = rank(S)
            seq.append((i + 1, rs, rank(np.concatenate([S, R])) - rs))
    print("（乘積數, S 的維度, 還沒蓋住的維度）：", seq)
    Sb, _ = rref(np.array(D))
    E = nullspace(Sb).reshape(-1, r, 12)
    print(f"S 的維度 {len(Sb)}，E 的維度 {len(E)}")
    lowrank = [e for e in E if rank(e) <= 8]
    if lowrank:
        U1, _ = rref(np.concatenate([e.T for e in lowrank]))
        perp = [i for i in range(len(P)) if not ((U1 @ cK[:, i]) % 2).any()]
        print(f"E 的基底裡秩 ≤ 8 的元素 {len(lowrank)} 個，欄空間合起來 {len(U1)} 維（U1）")
        print(f"c 垂直於 U1 的乘積 {len(perp)} 個，位置：{perp}")
    for lo, hi in ((0, 24), (24, 48), (48, 72), (72, 96), (96, len(P))):
        print(f"  第 {lo}–{hi} 個乘積的 c 張成 {rank(cK[:, lo:hi].T)} 維")


if __name__ == "__main__":
    main()
