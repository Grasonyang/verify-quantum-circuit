"""移植測試的第一段：只看公開 loader 的「乾淨欄」，用 block 貪婪法找乘積（平面覆蓋），和公開的乘積數比。

公開的 wired loader 有 3 個「雜項欄」（junk）；其他 13 欄上，它的 82 個快取張成的空間剛好是
bank 函數 + low 函數（張量模型，low 有 12 維）。這裡把 delta 限制在乾淨欄上、模掉 bank 與 low 函數，
再用舊的 loader_blocks.search_block 解（每個 block 幾個輸出由 --blocks 決定）。

用法：
    uv run python tools/dfthcsos/loader2/clean12.py --k 14 --blocks 8 8 7 --seeds 6
"""
import argparse
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
from replay import PUBLIC, NSEL, WORDQ, batch_bits, load_words, replay  # noqa: E402


def rank(M):
    M = np.array(M, dtype=np.uint8).copy()
    r = 0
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
        r += 1
        if r == M.shape[0]:
            break
    return r


def public_features(k, words):
    """公開 loader k 的 feature 空間 F（1、位址、kernel、82 個快取）與它寫進 word 的乘積數。"""
    r = replay(PUBLIC / f"angle_k_{k}.kmb", words, k)
    ev = [e for e in r["events"] if e[0] == "CCX"]
    caches = [e for e in ev if e[3] not in WORDQ]
    prods = [e for e in ev if e[3] in WORDQ]
    prev = batch_bits(words, k - 1)
    na = words.shape[0]
    kern = np.array([prev[j * 7 + 5] ^ prev[j * 7 + 6] for j in range(5)])
    F = np.concatenate([np.ones((1, na), bool), r["q0"][:NSEL], kern, np.array([e[4] & e[5] for e in caches])])
    return F, len(prods)


def find_junk(F, na):
    """找 3 個雜項欄：去掉它們之後 F 限制在其他欄上剛好等於 bank + low 函數。"""
    a = np.arange(na)
    bank = np.stack([(a >> 4) == b for b in range(77)])
    low = np.stack([(a & 15) == l for l in range(16)])
    sep = np.concatenate([bank, low])
    best = None
    for junk in itertools.combinations(range(16), 3):
        msk = ~np.isin(a & 15, junk)
        d = rank(F[:, msk]) + rank(sep[:, msk]) - rank(np.concatenate([F[:, msk], sep[:, msk]]))
        if best is None or d > best[0]:
            best = (d, junk, rank(F[:, msk]))
    return best


def clean_rows(delta, clean, na):
    """每個獨立輸出在乾淨欄上的 bank × low 矩陣（模掉 bank 0 那一列與第一個乾淨欄）。"""
    a = np.arange(na)
    mats = []
    for f in delta:
        M = np.zeros((77, 16), np.uint8)
        valid = np.zeros((77, 16), bool)
        M[a >> 4, a & 15] = f
        valid[a >> 4, a & 15] = True
        C = M[:, clean]
        D = C ^ C[:, :1] ^ C[:1, :] ^ C[0, 0]
        mats.append(D[1:, 1:])
    v = valid[:, clean][1:, 1:] & valid[1:, [clean[0]]]
    flat = np.array([m[v] for m in mats])  # 只看存在的位址
    # 挑獨立的輸出
    keep, cur = [], np.zeros((0, flat.shape[1]), np.uint8)
    for i in range(len(flat)):
        t = np.concatenate([cur, flat[i:i + 1]])
        if rank(t) > len(keep):
            keep.append(i)
            cur = t
    return [mats[i] for i in keep], v


def bits(v):
    out = 0
    for i in np.nonzero(v)[0]:
        out |= 1 << int(i)
    return out


def solve(args):
    mats, valid, blocks, seed = args
    import random
    import loader_blocks
    rng = random.Random(seed)
    order = list(range(len(mats)))
    if seed:
        rng.shuffle(order)
    width = mats[0].shape[1]
    total, per = 0, []
    pos = 0
    for m in blocks:
        mem = order[pos:pos + m]
        pos += m
        rows, dc = [], []
        for b in range(mats[0].shape[0]):
            row = d = 0
            for o, j in enumerate(mem):
                row |= bits(mats[j][b]) << (o * width)
                d |= bits(~valid[b]) << (o * width)
            rows.append(row)
            dc.append(d)
        found = loader_blocks.search_block(rows, len(mem), width, seed=seed * 7 + pos, dont_care=dc)
        per.append(len(found))
        total += len(found)
    return seed, total, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=14)
    ap.add_argument("--blocks", type=int, nargs="+", default=[8, 8, 7])
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--all-cols", action="store_true", help="不去掉雜項欄（15 維的張量模型）")
    a = ap.parse_args()
    words = load_words()
    na = words.shape[0]
    F, npub = public_features(a.k, words)
    d, junk, rf = find_junk(F, na)
    delta = batch_bits(words, a.k) ^ batch_bits(words, a.k - 1)
    clean = list(range(16)) if a.all_cols else [l for l in range(16) if l not in junk]
    mats, valid = clean_rows(delta, clean, na)
    print(f"k={a.k} 公開乘積 {npub}；雜項欄 {junk}（F 在乾淨欄上的維度 {rf}，和 bank+low 的交集 {d}）；"
          f"獨立輸出 {len(mats)}；low 維度 {mats[0].shape[1]}；blocks {a.blocks}", flush=True)
    assert sum(a.blocks) == len(mats), (sum(a.blocks), len(mats))
    with ProcessPoolExecutor(a.procs) as ex:
        res = list(ex.map(solve, [(mats, valid, a.blocks, s) for s in range(a.seeds)]))
    for seed, total, per in res:
        print(f"  seed {seed}: 乾淨欄乘積 {total} {per}")
    print(f"最好 {min(r[1] for r in res)}（公開 loader 全部只用 {npub} 個乘積，含雜項欄）")


if __name__ == "__main__":
    main()
