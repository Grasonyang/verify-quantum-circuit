"""在公開 loader 的乾淨欄上跑三角形 block 分解（tri_blocks），和公開的乘積數比（移植測試的第一段）。

用法：
    uv run python tools/dfthcsos/loader2/tri_clean12.py --k 14 --plan 8 7 8 --seeds 6
"""
import argparse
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
import tri_blocks  # noqa: E402
from clean12 import clean_rows, find_junk, public_features  # noqa: E402
from replay import batch_bits, load_words  # noqa: E402


def run(args):
    mats, valid, plan, seed, opts = args
    ctx = dict(opts, plan=plan, seed=seed, valid=valid)
    prods = tri_blocks.decompose(mats, ctx)
    ok = tri_blocks.check(mats, valid, prods)
    return seed, len(prods), ctx["log"], ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=14)
    ap.add_argument("--plan", type=int, nargs="+", default=[8, 7, 8])
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--block-tries", type=int, default=1)
    ap.add_argument("--no-col", action="store_true")
    ap.add_argument("--no-row", action="store_true")
    a = ap.parse_args()
    words = load_words()
    na = words.shape[0]
    F, npub = public_features(a.k, words)
    _, junk, _ = find_junk(F, na)
    clean = [l for l in range(16) if l not in junk]
    delta = batch_bits(words, a.k) ^ batch_bits(words, a.k - 1)
    mats, valid = clean_rows(delta, clean, na)
    print(f"k={a.k} 公開乘積 {npub}，雜項欄 {junk}，獨立輸出 {len(mats)}，plan {a.plan}", flush=True)
    assert sum(a.plan) == len(mats)
    opts = {"col_absorb": not a.no_col, "row_absorb": not a.no_row, "block_tries": a.block_tries}
    with ProcessPoolExecutor(a.procs) as ex:
        res = list(ex.map(run, [(mats, valid, a.plan, s, opts) for s in range(a.seeds)]))
    for seed, n, log, ok in res:
        print(f"  seed {seed}: 乾淨欄乘積 {n}（檢查 {'通過' if ok else '失敗'}） "
              + " | ".join(f"{b['outputs']} 輸出: 欄 {b['col']} 列 {b['row']} low {b['low_dims']} → {b['products']}" for b in log))
    print(f"最好 {min(r[1] for r in res if r[3])}（公開 {npub}）")


if __name__ == "__main__":
    main()
