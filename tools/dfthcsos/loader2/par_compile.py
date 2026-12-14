"""平行跑舊的 block 編譯器（tools/dfthcsos/loader_synth.py），每個 loader 試很多種子，取最便宜的。

用法：
    uv run python tools/dfthcsos/loader2/par_compile.py --words <含 angle_words 的 npz> --out out/loader2/<名字> \
        [--seeds 8] [--tries 8] [--block-tries 4] [--procs 18] [--only 2 3]

寫出 <out>/angle_k_*.kmb、<out>/submission.npz（從 --npz 複製）、<out>/stats.json。
每個 (loader, 種子) 一個行程，各幾十 MB；--procs 控制同時幾個。
這是張量模型（bank × low，75 個快取 + 每 6 個輸出一個 block）的基準線，不是新的解法。
"""
import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

OLD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OLD))

import numpy as np  # noqa: E402


def one(args):
    """編一個 loader 的一個種子，回傳 (k, seed, toffoli, kmx 文字, stats)。"""
    words_path, k, seed, tries, block_tries, block_size = args
    import loader_synth
    import loader_table
    with np.load(words_path, allow_pickle=False) as d:
        words = np.array(d["angle_words"], dtype=np.int64)
    table = loader_table.loader_tables(words, 5, 7)[k]
    c = loader_synth.compile_loader(table, words.shape[0], 5, 7, seed=seed, tries=tries,
                                    block_tries=block_tries, block_size=block_size)
    return k, seed, c.stats["toffoli"], c.to_kmx(7, 5), c.stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None, help="要複製成 submission.npz 的檔（預設同 --words）")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--tries", type=int, default=8)
    ap.add_argument("--block-tries", type=int, default=4)
    ap.add_argument("--block-size", type=int, default=6)
    ap.add_argument("--procs", type=int, default=18)
    ap.add_argument("--only", type=int, nargs="*", default=None)
    a = ap.parse_args()
    import kickmix as km
    a.out.mkdir(parents=True, exist_ok=True)
    ks = a.only if a.only else list(range(15))
    jobs = [(str(a.words), k, 1000 * s + k, a.tries, a.block_tries, a.block_size)
            for s in range(a.seeds) for k in ks]
    best = {}
    t0 = time.time()
    with ProcessPoolExecutor(a.procs) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        for f in as_completed(futs):
            k, seed, tof, kmx, stats = f.result()
            if k not in best or tof < best[k][0]:
                best[k] = (tof, seed, kmx, stats)
                km.Circuit(kmx).to_file(str(a.out / f"angle_k_{k}.kmb"), format="kmb")
                print(f"[{time.time() - t0:6.0f}s] k={k} seed={seed} toffoli={tof} "
                      f"(cache {stats['cached']}, products {stats['products']}, rank {stats['rank']})", flush=True)
    shutil.copy(a.npz or a.words, a.out / "submission.npz")
    total = sum(best[k][0] for k in ks)
    (a.out / "stats.json").write_text(json.dumps(
        {"total": total, "loaders": {k: dict(best[k][3], seed=best[k][1]) for k in ks}}, indent=1))
    print("total per pass", total, {k: best[k][0] for k in sorted(ks)})


if __name__ == "__main__":
    main()
