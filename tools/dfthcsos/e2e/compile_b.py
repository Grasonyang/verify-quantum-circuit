"""（e2e 版：compile_tri.py 的複本，多了 --brot、--J 參數；其他不變）
用三角形 block 分解（tri_blocks：列方向 + 欄方向吸收）編整組 ANGLE loader，其餘沿用舊的電路產生器。

用法：
    uv run python tools/dfthcsos/loader2/compile_tri.py --words <含 angle_words 的 npz> --out out/loader2/<名字> \
        [--seeds 4] [--procs 6] [--only 3 14]

快取仍是純的 bank 函數 + low 函數（75 個 AND）；每個 loader 試幾種 block 切法（plans），取乘積最少的。
寫出 angle_k_*.kmb、submission.npz（複製 --npz 或 --words）、stats.json。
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
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "loader2"))
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402


def plans_for(r):
    """r 個獨立輸出時要試的 block 切法。"""
    out = []
    q, rem = divmod(r, 6)
    base = [6] * q + ([rem] if rem else [])
    out.append(base)
    if rem:
        out.append([6] * (q - 1) + [rem, 6])
        out.append([rem] + [6] * q)
    if r >= 19:
        out.append([6, 6, 7] + _fill(r - 19))
        out.append([6, 6, 6, 7] + _fill(r - 25) if r >= 25 else [6, 7, 6] + _fill(r - 19))
    if r >= 31:
        # 乘積夠多之後可以吸收兩個 low 方向，那時 7 個輸出一個 block 比較划算
        out.append([6, 6, 6, 6, 7] + _fill(r - 31))
        out.append([6, 6, 7, 6, 7] + _fill(r - 32))
        out.append([6, 6, 7, 7, 7] + _fill(r - 33))
    uniq = []
    for p in out:
        if sum(p) == r and all(x > 0 for x in p) and p not in uniq:
            uniq.append(p)
    return uniq


def _fill(n):
    out = []
    while n > 0:
        s = min(6, n)
        out.append(s)
        n -= s
    return out


def one(args):
    words_path, k, seed, block_tries, num_dirs, brot, J = args
    import loader_synth
    import loader_table
    import tri_blocks
    with np.load(words_path, allow_pickle=False) as d:
        words = np.array(d["angle_words"], dtype=np.int64)
    table = loader_table.loader_tables(words, J, brot)[k]
    info = {}

    def tri(matrices, ctx):
        best = None
        for plan in plans_for(len(matrices)):
            c2 = {"plan": plan, "seed": ctx["seed"], "valid": ctx["valid"], "block_tries": block_tries,
                  "num_dirs": num_dirs}
            try:
                prods = tri_blocks.decompose(matrices, c2)
            except RuntimeError:
                # 避開方向之後貪婪法偶爾找不到元素：這個切法不避開再試一次
                c2["num_dirs"] = 0
                try:
                    prods = tri_blocks.decompose(matrices, c2)
                except RuntimeError:
                    continue
            if not tri_blocks.check(matrices, ctx["valid"], prods):
                raise AssertionError("分解不等於目標")
            if best is None or len(prods) < len(best[0]):
                best = (prods, plan, c2["log"])
        info["plan"], info["log"] = best[1], best[2]
        return best[0]

    loader_synth.DECOMPOSERS["tri"] = tri
    c = loader_synth.compile_loader(table, words.shape[0], J, brot, seed=seed, method="tri")
    return k, seed, c.stats["toffoli"], c.to_kmx(brot, J), dict(c.stats, **info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=Path, required=True)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--block-tries", type=int, default=2)
    ap.add_argument("--num-dirs", type=int, default=1)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--only", type=int, nargs="*", default=None)
    ap.add_argument("--brot", type=int, default=7)
    ap.add_argument("--J", type=int, default=5)
    a = ap.parse_args()
    import kickmix as km
    a.out.mkdir(parents=True, exist_ok=True)
    ks = a.only if a.only else list(range(-(-75 // a.J)))
    jobs = [(str(a.words), k, 1 + s, a.block_tries, a.num_dirs, a.brot, a.J) for s in range(a.seeds) for k in ks]
    best, t0 = {}, time.time()
    with ProcessPoolExecutor(a.procs) as ex:
        for f in as_completed([ex.submit(one, j) for j in jobs]):
            k, seed, tof, kmx, stats = f.result()
            if k not in best or tof < best[k][0]:
                best[k] = (tof, seed, kmx, stats)
                km.Circuit(kmx).to_file(str(a.out / f"angle_k_{k}.kmb"), format="kmb")
                print(f"[{time.time() - t0:6.0f}s] k={k} seed={seed} toffoli={tof} (cache {stats['cached']}, "
                      f"products {stats['products']}, rank {stats['rank']}, plan {stats['plan']}) "
                      + " ".join(f"[{b['outputs']}:c{b['col']}r{b['row']}→{b['products']}]" for b in stats["log"]), flush=True)
    shutil.copy(a.npz or a.words, a.out / "submission.npz")
    total = sum(best[k][0] for k in ks)
    (a.out / "stats.json").write_text(json.dumps(
        {"total": total, "loaders": {k: dict(best[k][3], seed=best[k][1]) for k in ks}}, indent=1))
    print("total per pass", total, {k: best[k][0] for k in sorted(ks)})


if __name__ == "__main__":
    main()
