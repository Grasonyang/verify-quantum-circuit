"""group 開頭的 loader：low 3 位元 + 滑動 bank 快取（issue #11 第三輪，技術 (b)）。

low 3 位元時 bank 有 153 個（8 個 bank 位元），bank 函數要 144 個 AND，82 個 ancilla 放不下。
做法是分兩段，bank 函數的 span 換一次：

    第一段 V0   = span{1, bank 位元, P, A}     （P 12 個、A 66 個 AND，加上 low 的 4 個 = 82 個 ancilla）
    換段        A 依反序用 HMR + 條件 CZ 反算（不花 Toffoli），再算 B（66 個 AND，只用 P 與 B 自己）
    第二段 Vend = span{1, bank 位元, P, B}

V0 + Vend 是全部的 bank 函數，所以每個輸出的線性剩餘一定補得起來。

乘積分解（loader_blocks 的符號）：H_β 是 bank β 那一列（30 個輸出 × 7 欄）。每個元素 e（c⊗x）
在各 bank 的係數排成 κ_e，乘積的因子是 A(κ) + L(·)，所以第一段的乘積要 κ ∈ K0（V0 裡的係數向量）。
對偶條件：κ_e ∈ K0  ⇔  e 的對偶向量在 W0 = H^T(K0^⊥) 上是 0  ⇔  W0 落在「其他元素」的 span 裡。
所以元素分兩組、全部線性獨立：
    E1（第一段）的 span ⊇ Wend，E2（第二段）的 span ⊇ W0，E1 ∪ E2 的 span ⊇ RS。
E2 只能用 E2 自己去蓋 W0（不能借 E1），所以分三步貪婪：先 E1 蓋 Wend，再 E2 蓋 W0（和 E1 獨立），
最後補 RS 剩下的維度（放進 E1）。

最後一個 bank（152）只有 low 0..2，它的指示函數 b7·b4·b3 放進 P，所以它的係數隨便。

**結果：做不到，沒有接進編譯器。** 第一步（E1 蓋 66 維的 Wend）貪婪要 96 個乘積、192 維，
block 空間只有 210 維，第二步就找不到和 E1 獨立的元素了。原因是 W 是一般位置的子空間：
要讓 rank-1 元素（c⊗x，30 + 7 個參數）的 span 含住一個 d 維的一般子空間，
自由度要 n·36 ≥ d·(210 − n)，d = 66 時 n ≥ 136；E1、E2 各要 136 個，加起來超過 210。
公開的 group 開頭 loader 不是兩段：82 個 AND 之後先 26 個乘積，接著每個乘積換兩個方向
（HMR 一個、AND 一個，共 62 次），最後 38 個乘積不換（loader_trace.py 的 pattern）。

用法（只做分解、不產生電路）：
    .venv/bin/python tools/dfthcsos/loader_sliding.py --words <submission.npz> --k 1
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np

from gf2 import Basis, bits_of, from_bools
from loader_bigblock import BigBlockSearch
from loader_blocks import kron

LOW_BITS = 3


# ---- bank 空間的向量（int，第 β 位是 bank β 的值）----

def bank_bit_vectors(num_banks, bank_bits):
    return [sum(1 << b for b in range(num_banks) if (b >> i) & 1) for i in range(bank_bits)]


def _random_member(basis_vectors, rng):
    """span 裡的一個隨機向量（不是 0）。"""
    while True:
        v = 0
        for b in basis_vectors:
            if rng.random() < 0.5:
                v ^= b
        if v:
            return v


def plan_spans(num_banks, bank_bits, rng, num_p=12, num_a=66, num_b=None):
    """選 P、A、B 三組 AND（每個是 (p, q)，p、q 是當時 span 裡的 bank 向量）。

    回傳 dict：P、A、B（list of (p, q, p&q)），以及 V0、Vend 的基底。
    """
    ones = (1 << num_banks) - 1
    bits = bank_bit_vectors(num_banks, bank_bits)
    base = [ones] + bits
    # P 先放 bank 152 的指示函數（b4·b3·b7），其他隨機
    last = num_banks - 1
    need = [i for i in range(bank_bits) if (last >> i) & 1]
    P = []
    acc = bits[need[0]]
    for i in need[1:]:
        P.append((acc, bits[i], acc & bits[i]))
        acc &= bits[i]
    if acc != 1 << last:
        raise ValueError("最後一個 bank 的指示函數不是位元單項式")
    span0 = Basis()
    for v in base + [r[2] for r in P]:
        span0.add(v, 0)
    P += _grow(span0, base + [r[2] for r in P], num_p - len(P), rng)
    common = base + [r[2] for r in P]
    v0 = span0.copy()
    A = _grow(v0, list(common), num_a, rng)
    total = num_banks - len(v0)
    num_b = total if num_b is None else num_b
    # B：只用 P 與 B 自己，而且要和 V0 獨立（V0 + Vend = 全部）
    union = v0.copy()
    vend = Basis()
    for v in common:
        vend.add(v, 0)
    B = []
    live = list(common)
    for _ in range(num_b):
        for _attempt in range(10000):
            p, q = _random_member(live, rng), _random_member(live, rng)
            f = p & q
            if not union.contains(f):
                break
        else:
            raise RuntimeError("找不到和 V0 獨立的新方向")
        union.add(f, 0)
        vend.add(f, 0)
        live.append(f)
        B.append((p, q, f))
    if len(union) != num_banks:
        raise RuntimeError(f"V0 + Vend 只有 {len(union)} 維")
    return {"P": P, "A": A, "B": B, "V0": v0, "Vend": vend}


def _grow(span, live, count, rng):
    """隨機 AND 加 count 個新方向（span、live 會被改）。"""
    out = []
    for _ in range(count):
        for _attempt in range(10000):
            p, q = _random_member(live, rng), _random_member(live, rng)
            f = p & q
            if span.add(f, 0):
                break
        else:
            raise RuntimeError("找不到新方向")
        live.append(f)
        out.append((p, q, f))
    return out


# ---- 對偶條件 ----

def coefficient_space(span, num_banks):
    """K = {κ ∈ GF(2)^{1..num_banks-2} : (0, κ, *) ∈ span}，回傳它的正交補（int 向量，第 i 位是 bank i+1）。

    最後一個 bank 的指示函數在 span 裡，所以那個座標不管；bank 0 的座標要是 0。
    """
    n = num_banks - 2  # bank 1..num_banks-2
    last = num_banks - 1
    vecs = []
    zero0 = None
    rows = [r[0] for r in span.rows.values()]
    # 先把 bank 0 的座標消掉：取一個 bank 0 為 1 的向量當 pivot
    for v in rows:
        if v & 1:
            zero0 = v
            break
    for v in rows:
        if v & 1:
            v ^= zero0
        v &= ~(1 << last)
        v >>= 1
        if v:
            vecs.append(v)
    return orthogonal_complement(vecs, n)


def orthogonal_complement(vectors, n):
    """{φ : φ·v = 0 對所有 v} 的基底（int，n 位元）。"""
    M = np.zeros((len(vectors), n), dtype=np.uint8)
    for i, v in enumerate(vectors):
        for j in bits_of(v):
            M[i, j] = 1
    # 列化簡
    pivots = []
    r = 0
    for c in range(n):
        hit = np.nonzero(M[r:, c])[0]
        if len(hit) == 0:
            continue
        p = r + hit[0]
        M[[r, p]] = M[[p, r]]
        others = np.nonzero(M[:, c])[0]
        for i in others:
            if i != r:
                M[i] ^= M[r]
        pivots.append(c)
        r += 1
        if r == M.shape[0]:
            break
    free = [c for c in range(n) if c not in set(pivots)]
    out = []
    for f in free:
        phi = 1 << f
        for i, pc in enumerate(pivots):
            if M[i, f]:
                phi |= 1 << pc
        out.append(phi)
    return out


def dual_target(rows, complement):
    """W = { Σ_β φ[β] H_β : φ ∈ complement }（rows[i] 是 bank i+1 的 H）。"""
    out = []
    for phi in complement:
        w = 0
        for i in bits_of(phi):
            w ^= rows[i]
        out.append(w)
    return out


# ---- 分三步的貪婪 ----

class PhasedSearch(BigBlockSearch):
    """元素分組的大 block 貪婪：S 是全部元素（檢查獨立、解係數），Q 與 S_phase 是這一步的。"""

    def __init__(self, rows, m, width, rng, dont_care=None):
        super().__init__(rows, m, width, rng, dont_care)
        # 每一步：(span 從第幾個乘積算起, 這一步第一個新乘積的編號, 段)
        # 註：step() 的向前看會暫時加乘積再還原 self.products，所以「這一步的元素」每次從 products 重算
        self.ranges = []

    def begin(self, targets, phase, use_all=False):
        """開始一步：Q = span(targets) + 這一步的元素。use_all 時這一步的元素就是全部元素。"""
        first = len(self.products)
        self.ranges.append((0 if use_all else first, first, phase))
        self.Q = self.phase_span()
        for t in targets:
            self.Q.add(t, 0)

    def phase_span(self):
        start = self.ranges[-1][0]
        basis = Basis()
        for c, x, y in self.products[start:]:
            for v in (x, y) if y else (x,):
                basis.add(kron(c, v, self.width), 0)
        return basis

    def phase_of(self, i):
        """第 i 個乘積屬於第幾段（看它是在哪一步加的）。"""
        owner = 1
        for _, first, phase in self.ranges:
            if first <= i:
                owner = phase
        return owner

    def deficiency(self):
        return len(self.Q) - len(self.phase_span())

    def run_phase(self):
        while self.deficiency() > 0:
            self.step()


class PhaseFailed(RuntimeError):
    """某一步找不到和前面獨立的元素；stats 記錄到那時為止的乘積數與維度。"""

    def __init__(self, stats):
        super().__init__(f"第 {len(stats)} 步失敗：{stats}")
        self.stats = stats


def phased_decomposition(rows, m, width, k0_perp, kend_perp, seed, dont_care):
    """回傳 list of (phase, c, x, y, a, b)。a、b 是 bank 係數（第 i 位 = rows[i] 那個 bank）。"""
    rng = random.Random(seed)
    clean = [r for r, dc in zip(rows, dont_care) if not dc]
    w0 = dual_target(rows, k0_perp)
    wend = dual_target(rows, kend_perp)
    search = PhasedSearch(rows, m, width, rng, dont_care)
    stats = []
    for targets, phase in ((wend, 1), (w0, 2)):
        search.begin(targets, phase)
        start = len(search.products)
        try:
            search.run_phase()
        except RuntimeError:
            stats.append({"phase": phase, "products": len(search.products) - start, "dim_S": len(search.S),
                          "failed": True})
            raise PhaseFailed(stats) from None
        stats.append({"phase": phase, "products": len(search.products) - start, "dim_S": len(search.S)})
    search.begin(clean, 1, use_all=True)
    search.run_phase()
    # 有 don't care 的列（最後一個 bank）：蓋不住就當一般的列再補
    while True:
        missing = [r for r, dc in zip(rows, dont_care) if dc and not search._with_dont_care(dc).contains(r)]
        if not missing:
            break
        search.Q.add(missing[0], 0)
        search.run_phase()
    a, b = search.coefficients()
    return [(search.phase_of(i), c, x, y, a[i], b[i]) for i, (c, x, y) in enumerate(search.products)]


def bank_vector(coef):
    """係數（第 i 位 = bank i+1）→ bank 向量（第 β 位 = bank β）。"""
    return coef << 1


# ---- 一個 loader：輸出 → 乘積分解 ----

def output_residuals(table, num_vectors, J, brot):
    """kernel 之外的輸出、獨立的那一組、每個輸出模掉（位元、kernel、所有 bank / low 函數）的剩餘。"""
    from loader_synth import address_split
    sel_bits = (num_vectors - 1).bit_length()
    pivots = {pivot for _, pivot, _ in table["kernel"]}
    outputs = [o for o in range(J * brot) if o not in pivots]
    bank, low = address_split(num_vectors, LOW_BITS)
    full = Basis()
    full.add((1 << num_vectors) - 1, 0)
    for i in range(sel_bits):
        full.add(from_bools((np.arange(num_vectors) >> i) & 1), 0)
    for _, _, func in table["kernel"]:
        full.add(func, 0)
    for b in range(int(bank.max()) + 1):
        full.add(from_bools(bank == b), 0)
    for l in range(1 << LOW_BITS):
        full.add(from_bools(low == l), 0)
    residual = {o: full.canonical(table["delta"][o]) for o in outputs}
    independent = Basis()
    basis_outputs = [o for o in outputs if independent.add(residual[o], 1 << o)]
    return outputs, basis_outputs, residual


def block_rows(matrices, valid):
    """每個 bank（1..）的 H_β 與 don't care（排法同 loader_synth._blocks_in_order）。"""
    width = matrices[0].shape[1]
    rows, dont_care = [], []
    for r in range(matrices[0].shape[0]):
        row = dc = 0
        for o, M in enumerate(matrices):
            row |= _bits(M[r, :]) << (o * width)
            dc |= _bits(~valid[r, :]) << (o * width)
        rows.append(row)
        dont_care.append(dc)
    return rows, dont_care


def _bits(values):
    out = 0
    for i in np.nonzero(values)[0]:
        out |= 1 << int(i)
    return out


def decompose(table, num_vectors, J, brot, plan, seed=0):
    """乘積分解。回傳 dict：outputs、basis_outputs、residual、products（list of (phase, mask, a, b, x, y)）。"""
    from loader_synth import address_split, column_matrix
    outputs, basis_outputs, residual = output_residuals(table, num_vectors, J, brot)
    bank, low = address_split(num_vectors, LOW_BITS)
    num_banks, num_cols = int(bank.max()) + 1, 1 << LOW_BITS
    valid = np.zeros((num_banks, num_cols), dtype=bool)
    valid[bank, low] = True
    matrices = [column_matrix(residual[o], bank, low, num_banks, num_cols)[1:, 1:] for o in basis_outputs]
    rows, dont_care = block_rows(matrices, valid[1:, 1:])
    k0_perp = coefficient_space(plan["V0"], num_banks)
    kend_perp = coefficient_space(plan["Vend"], num_banks)
    found = phased_decomposition(rows, len(basis_outputs), num_cols - 1, k0_perp, kend_perp, seed, dont_care)
    for phase, c, x, y, a, b in found:
        span = plan["V0"] if phase == 1 else plan["Vend"]
        for coef in (a, b):
            if coef and not span.contains(bank_vector(coef)):
                raise AssertionError("係數不在這一段的 span 裡")
    return {"outputs": outputs, "basis_outputs": basis_outputs, "residual": residual,
            "products": [(phase, c, a, b, x, y) for phase, c, x, y, a, b in found]}


def main():
    parser = argparse.ArgumentParser(description="group 開頭 loader 的兩段 span 分解（只做分解、印乘積數）")
    parser.add_argument("--words", type=Path, required=True, help="含 angle_words 的 npz")
    parser.add_argument("--k", type=int, nargs="+", default=[1])
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--J", type=int, default=5)
    parser.add_argument("--brot", type=int, default=7)
    args = parser.parse_args()
    import loader_table
    with np.load(args.words, allow_pickle=False) as data:
        words = np.array(data["angle_words"], dtype=np.int64)
    tables = loader_table.loader_tables(words, args.J, args.brot)
    num_vectors = words.shape[0]
    num_banks = ((num_vectors - 1) >> LOW_BITS) + 1
    bank_bits = (num_banks - 1).bit_length()
    for k in args.k:
        for s in range(args.seeds):
            plan = plan_spans(num_banks, bank_bits, random.Random(100 + s))
            ands = len(plan["P"]) + len(plan["A"]) + len(plan["B"]) + 4
            try:
                res = decompose(tables[k], num_vectors, args.J, args.brot, plan, seed=s)
            except PhaseFailed as err:
                print(f"loader {k} seed {s}：失敗，{err.stats}（AND {ands}）", flush=True)
                continue
            phases = [p[0] for p in res["products"]]
            print(f"loader {k} seed {s}：乘積 {len(phases)}（第一段 {phases.count(1)}、第二段 {phases.count(2)}），"
                  f"AND {ands}，合計 {ands + len(phases)}", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
