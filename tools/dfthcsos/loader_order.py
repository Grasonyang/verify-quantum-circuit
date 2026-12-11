"""列順序對自寫 loader 編譯器的影響（issue #2）：代理指標、局部搜尋、寫出重排的 npz。

背景：loader 的位址就是 word 表的列號。每個 r 區塊（9 塊，每塊 127 列，從第 76 列起）內的列可以任意重排，
只要 W 的 b 維、U 的列跟著排，所有化學指標都不變；所以列順序是免費的自由度。

代理指標：每個 loader 的 35 個 delta 位元，模掉「只看 bank」與「只看 low」的函數（92 維）之後的秩。
編譯器的乘積數約等於 6.5 × 這個秩（block 大小 6，每個 block 約 38–39 個乘積），所以秩幾乎就是成本。
秩下降只會來自精確的線性相依：某個 delta 位元（或幾個的 XOR）剛好是 c(bank) + h(low)。

用法（在 repo 根目錄；python 用 .venv）：
    python tools/dfthcsos/loader_order.py correlate --words <npz>      # 代理 vs 編譯器
    python tools/dfthcsos/loader_order.py search --words <npz> --out <npz> --seconds 600 --seed 0
    python tools/dfthcsos/loader_order.py write --words <npz> --perm <perm.npy> --out <npz>
"""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loader_synth  # noqa: E402
import loader_table  # noqa: E402
from gf2 import Basis, from_bools  # noqa: E402

N_VEC = 1219
R, B = 9, 127
FIRST = 76  # 前 76 列是一體向量，之後是 R 個區塊
J, BROT, LOW_BITS = 5, 7, 4


def blocks():
    """可以互換的列群：前 76 列、以及 9 個二體區塊。"""
    return [np.arange(FIRST)] + [np.arange(FIRST + r * B, FIRST + (r + 1) * B) for r in range(R)]


def random_perm(rng, fraction=1.0, keep_low=False):
    """每個群內隨機重排的置換（perm[i] = 新位置 i 放原本的哪一列）。fraction < 1 時只動一部分列。

    keep_low：只在 i mod 16 相同的位置之間換（公開表的 bit 0 相依靠這個，換出這個類別就全毀）。
    """
    perm = np.arange(N_VEC)
    for grp in blocks():
        if keep_low:
            for l in range(1 << LOW_BITS):
                cls = grp[(grp & ((1 << LOW_BITS) - 1)) == l]
                perm[cls] = rng.permutation(cls)
        elif fraction >= 1.0:
            perm[grp] = rng.permutation(grp)
        else:
            k = int(round(fraction * len(grp)))
            if k >= 2:
                chosen = rng.choice(grp, size=k, replace=False)
                perm[chosen] = rng.permutation(chosen)
    return perm


# ---------------------------------------------------------------- 代理指標
_BANK, _LOW = loader_synth.address_split(N_VEC, LOW_BITS)
_SPAN = Basis()
for _b in range(int(_BANK.max()) + 1):
    _SPAN.add(from_bools(_BANK == _b), 0)
for _l in range(1 << LOW_BITS):
    _SPAN.add(from_bools(_LOW == _l), 0)


def loader_ranks(words):
    """每個 loader：35 個 delta 位元模掉 span 後的秩。"""
    ranks = []
    for table in loader_table.loader_tables(words, J, BROT):
        basis = Basis()
        ranks.append(sum(basis.add(_SPAN.canonical(d), 0) for d in table["delta"]))
    return ranks


# ---------------------------------------------------------------- 距離（軟代理）
def delta_columns(words):
    """所有 loader 的 delta 位元，攤成 (N_VEC, 15*35) 的 0/1 矩陣（每列是一個列的資料，和列順序一起動）。"""
    cols = []
    for table in loader_table.loader_tables(words, J, BROT):
        for d in table["delta"]:
            cols.append(np.unpackbits(np.frombuffer(d.to_bytes((N_VEC + 7) // 8, "little"), dtype=np.uint8),
                                      bitorder="little")[:N_VEC])
    return np.stack(cols, axis=1).astype(np.int8)


_NB = int(_BANK.max()) + 1
_NC = 1 << LOW_BITS


def additive_distance(G, iters=6):
    """每個欄 g（長 N_VEC 的 0/1）到 {c(bank) + h(low)} 的最短漢明距離（交替多數決，是上界）。

    G：(N_VEC, T)。回傳長 T 的整數陣列。h 從 low 的多數決起手，再交替更新 c、h。
    """
    T = G.shape[1]
    grid = np.zeros((_NB, _NC, T), dtype=np.int8)
    valid = np.zeros((_NB, _NC, 1), dtype=np.int8)
    grid[_BANK, _LOW] = G
    valid[_BANK, _LOW] = 1
    cnt_col = valid.sum(axis=0)  # (NC, 1)
    cnt_row = valid.sum(axis=1)  # (NB, 1)
    h = (2 * (grid.sum(axis=0)) > cnt_col).astype(np.int8)  # (NC, T)
    for _ in range(iters):
        r = (grid ^ h[None]) * valid
        c = (2 * r.sum(axis=1) > cnt_row).astype(np.int8)  # (NB, T)
        r = (grid ^ c[:, None]) * valid
        h = (2 * r.sum(axis=0) > cnt_col).astype(np.int8)
    resid = ((grid ^ h[None] ^ c[:, None]) * valid).sum(axis=(0, 1))
    return resid


# ---------------------------------------------------------------- 寫出
def apply_perm(npz_in, perm, npz_out):
    """把列重排寫成新的 npz：angle_words、U（二體區塊）、W 的 b 維一起排；H2_I 只依 (r, c)，不用動。"""
    data = dict(np.load(npz_in, allow_pickle=False))
    if (np.sort(perm) != np.arange(N_VEC)).any():
        raise ValueError("perm 不是置換")
    for grp, new in zip(blocks(), (perm[g] for g in blocks())):
        if not (np.sort(new) == grp).all():
            raise ValueError("perm 跨出了區塊")
    data["angle_words"] = data["angle_words"][perm]
    if "U" in data:
        U = data["U"]
        two = perm[FIRST:] - FIRST  # 區塊內的新順序（全域列號 → 二體列號）
        flat = U.reshape(R * B, -1)[two]
        data["U"] = flat.reshape(U.shape)
        W = data["W"]
        data["W"] = W.reshape(R * B, -1)[two].reshape(W.shape) if W.shape[:2] == (R, B) else W
    np.savez(npz_out, **data)


# ---------------------------------------------------------------- 編譯器成本
def compile_cost(words, tries=1, block_tries=1, loaders=None):
    """跑自寫編譯器（不寫檔、不驗證），回傳每個 loader 的 (Toffoli, 乘積, rank)。"""
    out = []
    tables = loader_table.loader_tables(words, J, BROT)
    for k, table in enumerate(tables):
        if loaders is not None and k not in loaders:
            continue
        circuit = loader_synth.compile_loader(table, N_VEC, J, BROT, seed=k, tries=tries,
                                              block_tries=block_tries)
        s = circuit.stats
        out.append((s["toffoli"], s["products"], s["rank"]))
    return out


# ---------------------------------------------------------------- 搜尋
class Search:
    """以「加權距離」為目標的模擬退火，只在群內交換兩列。

    目標 = Σ_t w_t · f(dist_t)：t 走遍所有 delta 位元欄；f = sqrt，凹函數鼓勵把某幾欄壓到 0（精確相依才省成本）。
    已經是精確相依的欄（公開順序裡 dist = 0 的）權重 big，保住現有的省。
    """

    def __init__(self, words, rng, big=50.0):
        self.words = words
        self.rng = rng
        self.G = delta_columns(words)
        d0 = additive_distance(self.G)
        self.weight = np.where(d0 == 0, big, 1.0)
        self.cur = self.score(self.G)
        self.perm = np.arange(N_VEC)
        self.groups = [g for g in blocks() if len(g) > 1]

    def score(self, G):
        d = additive_distance(G)
        return float((self.weight * np.sqrt(d)).sum())

    def zeros(self, G=None):
        return int((additive_distance(self.G if G is None else G) == 0).sum())

    def run(self, seconds, log=print):
        t0 = time.time()
        temp0, steps = 2.0, 0
        best, best_perm = self.cur, self.perm.copy()
        while time.time() - t0 < seconds:
            frac = (time.time() - t0) / seconds
            temp = temp0 * (1 - frac) + 1e-3
            grp = self.groups[self.rng.integers(len(self.groups))]
            p, q = self.rng.choice(grp, size=2, replace=False)
            self.G[[p, q]] = self.G[[q, p]]
            new = self.score(self.G)
            if new <= self.cur or self.rng.random() < math.exp((self.cur - new) / temp):
                self.cur = new
                self.perm[[p, q]] = self.perm[[q, p]]
                if new < best:
                    best, best_perm = new, self.perm.copy()
            else:
                self.G[[p, q]] = self.G[[q, p]]
            steps += 1
            if steps % 2000 == 0:
                log(f"  [{time.time() - t0:6.0f}s] step {steps} cur {self.cur:.1f} best {best:.1f} "
                    f"零距離欄 {self.zeros()}")
        return best_perm, best


def _shuffle_job(job):
    path, seed, tries, block_tries = job
    words = load_words(path)
    perm = random_perm(np.random.default_rng(seed), keep_low=True)
    w = words[perm]
    cc = compile_cost(w, tries=tries, block_tries=block_tries)
    return seed, sum(c[0] for c in cc), sum(loader_ranks(w)), perm


def log(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def load_words(path):
    with np.load(path, allow_pickle=False) as data:
        return np.array(data["angle_words"], dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description="列順序：代理指標、搜尋、寫出")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("correlate", help="代理指標（秩）和編譯器乘積數的相關性")
    p.add_argument("--words", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("shuffle", help="保持 i mod 16 的隨機重排：rank 與編譯器成本的分布（多行程）")
    p.add_argument("--words", type=Path, required=True)
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--procs", type=int, default=18)
    p.add_argument("--tries", type=int, default=1)
    p.add_argument("--block-tries", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", type=Path, help="把成本最低的 perm 存成 .npy")
    p = sub.add_parser("search", help="模擬退火找更好的順序")
    p.add_argument("--words", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="輸出的 perm .npy")
    p.add_argument("--seconds", type=float, default=600)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("write", help="把 perm 套用到 npz")
    p.add_argument("--words", type=Path, required=True)
    p.add_argument("--perm", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "correlate":
        words = load_words(args.words)
        rng = np.random.default_rng(args.seed)
        log("fraction  rank 總和   編譯器乘積總和（tries=1）   Toffoli 總和")
        for fraction in (0.0, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0):
            perm = random_perm(rng, fraction)
            w = words[perm]
            ranks = loader_ranks(w)
            cc = compile_cost(w)
            log(f"{fraction:8.2f}  {sum(ranks):6d}  {sum(c[1] for c in cc):8d}  {sum(c[0] for c in cc):8d}")
    elif args.cmd == "shuffle":
        from multiprocessing import Pool
        words = load_words(args.words)
        jobs = [(str(args.words), args.seed * 100000 + i, args.tries, args.block_tries) for i in range(args.n)]
        with Pool(args.procs) as pool:
            results = pool.map(_shuffle_job, jobs)
        results.sort(key=lambda r: r[1])
        for seed, total, rank, perm in results[:10]:
            log(f"seed {seed}: Toffoli {total}，rank 總和 {rank}")
        totals = np.array([r[1] for r in results])
        log(f"{len(results)} 個重排：Toffoli 最小 {totals.min()}、中位 {int(np.median(totals))}、最大 {totals.max()}")
        if args.save:
            np.save(args.save, results[0][3])
    elif args.cmd == "search":
        words = load_words(args.words)
        search = Search(words, np.random.default_rng(args.seed))
        log(f"起點：零距離欄 {search.zeros()}，目標 {search.cur:.1f}，rank 總和 {sum(loader_ranks(words))}")
        perm, best = search.run(args.seconds, log)
        np.save(args.out, perm)
        w = words[perm]
        log(f"結束：目標 {best:.1f}，零距離欄 {search.zeros()}，rank 總和 {sum(loader_ranks(w))}")
    elif args.cmd == "write":
        apply_perm(args.words, np.load(args.perm), args.out)
        log(f"寫出 {args.out}")


if __name__ == "__main__":
    main()
