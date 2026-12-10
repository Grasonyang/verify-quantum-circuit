"""把一個 ANGLE_k 的 delta 表編成電路（loader_circuit.LoaderCircuit）。

位址 a 拆成 bank = a >> low_bits 與 low = a & (2^low_bits - 1)（預設 low_bits = 4：77 個 bank × 16 欄）。

步驟：
  1. kernel feature：λ·delta = 0 的組合在兩個方向都等於 λ·batch[k-1]，用 CX 疊在 pivot 上就是免費的
     feature；pivot 那一位的 delta 會自動對（見 loader_table.loader_tables）。
  2. 快取：bank 位元與 low 位元的單項式（AND），直到「所有只看 bank 的函數」與「所有只看 low 的函數」
     都在 span 裡（約 69 + 11 個 Toffoli，kernel feature 已涵蓋的不用再算）。
  3. 剩下的部分模掉 span 之後，每個輸出位元是一個 bank × low 的矩陣 M（模掉列常數與欄常數）。
     一個乘積 (A1 + δ2)(A2 + δ1)（A 是 bank 函數、δ 是 low 函數）剛好貢獻 A1⊗δ1 + A2⊗δ2：
     一個 Toffoli 處理兩欄。乘積的分解交給 decompose_* 函數。
  4. 線性剩餘用 CX 補，最後 HMR + CZ 反算快取。
"""

import itertools
import random

import numpy as np

from gf2 import Basis, bits_of, from_bools, to_bools
import loader_blocks
import loader_reuse
from loader_circuit import LoaderCircuit

QUBIT_CAP = 128


def address_split(num_vectors, low_bits):
    a = np.arange(num_vectors)
    return a >> low_bits, a & ((1 << low_bits) - 1)


def cache_monomials(circuit, bit_indices):
    """依次數由低到高，把位元單項式 AND 進 ancilla，只留會增加 span 的。回傳用掉的 Toffoli 數。"""
    used = 0
    bit_funcs = {i: circuit.address_bit(i) for i in bit_indices}
    mono = {(i,): bit_funcs[i] for i in bit_indices}
    for degree in range(2, len(bit_indices) + 1):
        for combo in itertools.combinations(bit_indices, degree):
            head, last = combo[:-1], combo[-1]
            func = mono[head] & bit_funcs[last]
            mono[combo] = func
            if circuit.in_span(func):
                continue
            circuit.cache_and(mono[head], bit_funcs[last])
            used += 1
    return used


def column_matrix(func, bank, low, num_banks, num_cols):
    """位址函數 → bank × low 矩陣，模掉列常數與欄常數：M[b, l] = f(b,l)+f(b,0)+f(0,l)+f(0,0)。

    不存在的位址（最後一個 bank 的後段）當 0：那些位址不會被模擬，值是多少都可以。
    """
    values = to_bools(func, len(bank))
    F = np.zeros((num_banks, num_cols), dtype=np.uint8)
    valid = np.zeros((num_banks, num_cols), dtype=bool)
    F[bank, low] = values
    valid[bank, low] = True
    M = F ^ F[:, :1] ^ F[:1, :] ^ F[0, 0]
    M[~valid] = 0
    M[0, :] = 0
    M[:, 0] = 0
    return M


def decompose_columns(matrices, ctx):
    """最簡單的分解：同一個輸出的欄兩兩配對，每對一個乘積（每個輸出約 8 個 Toffoli）。"""
    width = ctx["num_cols"] - 1
    products = []
    for j, M in enumerate(matrices):
        cols = [l for l in range(width) if M[:, l].any()]
        for i in range(0, len(cols), 2):
            l1 = cols[i]
            l2 = cols[i + 1] if i + 1 < len(cols) else None
            a = _column_bits(M[:, l1])
            b = _column_bits(M[:, l2]) if l2 is not None else 0
            products.append((1 << j, a, b, 1 << l1, 0 if l2 is None else 1 << l2))
    return products


def decompose_blocks(matrices, ctx):
    """每 block_size 個輸出一個 block，用 loader_blocks 的貪婪法找共用的乘積。

    輸出怎麼分組會影響結果：第 0 次照原順序，之後每次隨機打亂（共 ctx["tries"] 次），取乘積最少的。
    """
    rng = random.Random(ctx["seed"])
    best = None
    for attempt in range(ctx["tries"]):
        order = list(range(len(matrices)))
        if attempt:
            rng.shuffle(order)
        products = _blocks_in_order(matrices, order, ctx, seed=ctx["seed"] * 100 + attempt)
        if best is None or len(products) < len(best):
            best = products
    return best


def _blocks_in_order(matrices, order, ctx, seed):
    """依 order 每 block_size 個輸出一個 block。

    ctx["reuse"]：後面的 block 先吸收前面 block 的乘積（loader_reuse，免費的扇出）。
    ctx["block_tries"]：每個 block 的貪婪跑幾次（不同亂數），取乘積最少的。
    """
    m = ctx["block_size"]
    width = ctx["num_cols"] - 1
    num_rows = matrices[0].shape[0]
    skip_rows = {r for r in range(num_rows) if not ctx["valid"][r, :].all()}
    rng = random.Random(seed)
    products = []  # [mask, a, b, x, y]；mask 之後可能被後面的 block 加上輸出
    for start in range(0, len(order), m):
        members = order[start:start + m]
        slots = [[_column_bits(matrices[j][r, :]) for r in range(num_rows)] for j in members]
        if ctx.get("reuse") and products:
            loader_reuse.absorb_earlier(slots, members, products, width, skip_rows, rng)
        rows, dont_care = [], []
        for bank in range(num_rows):
            row = dc = 0
            for o in range(len(members)):
                row |= slots[o][bank] << (o * width)
                dc |= _column_bits(~ctx["valid"][bank, :]) << (o * width)
            rows.append(row)
            dont_care.append(dc)
        best = None
        for t in range(ctx.get("block_tries", 1)):
            found = loader_blocks.search_block(rows, len(members), width, seed=seed + start + 1000 * t,
                                               dont_care=dont_care)
            if best is None or len(found) < len(best):
                best = found
        for c, x, y, a, b in best:
            mask = sum(1 << members[o] for o in bits_of(c))
            products.append([mask, a, b, x, y])
    return [tuple(p) for p in products]


DECOMPOSERS = {"columns": decompose_columns, "blocks": decompose_blocks}


def _column_bits(values):
    """0/1 陣列 → int（第 i 位是 values[i]）。"""
    out = 0
    for i in np.nonzero(values)[0]:
        out |= 1 << int(i)
    return out


def product_factors(a, b, x, y, ctx):
    """乘積 c ⊗ (a x^T + b y^T) 的兩個因子函數 (f1, f2)；用不到時回傳 None。

    a、b 是 bank 係數（第 i 位 = bank i+1），x、y 是 low 係數（第 i 位 = 欄 i+1）。
    (A(a) + L(y)) · (A(b) + L(x)) 模掉 bank 與 low 函數後正好是 a⊗x + b⊗y。
    """
    terms = [(u, v) for u, v in ((a, x), (b, y)) if u and v]
    if not terms:
        return None
    if len(terms) == 1:
        u, v = terms[0]
        return ctx["bank_func"](u), ctx["low_func"](v)
    return ctx["bank_func"](a) ^ ctx["low_func"](y), ctx["bank_func"](b) ^ ctx["low_func"](x)


def compile_loader(table, num_vectors, J, brot, low_bits=4, method="blocks", block_size=6, tries=1, seed=0,
                   reuse=True, block_tries=1):
    """編一個 ANGLE_k。table 來自 loader_table.loader_tables。回傳 LoaderCircuit。"""
    sel_bits = (num_vectors - 1).bit_length()
    num_words = J * brot
    selection = list(range(sel_bits))
    words = list(range(sel_bits, sel_bits + num_words))
    ancillas = list(range(sel_bits + num_words, QUBIT_CAP))
    circuit = LoaderCircuit(num_vectors, selection, words, ancillas)

    # 1. kernel feature
    pivots = set()
    kernel_ops = []
    for lam, pivot, func in table["kernel"]:
        pivots.add(pivot)
        kernel_ops += [("CX", words[i], words[pivot]) for i in bits_of(lam) if i != pivot]
        circuit.add_free_feature(words[pivot], func)
    circuit.ops += kernel_ops

    # 2. 快取 bank 與 low 函數
    cache_monomials(circuit, list(range(low_bits, sel_bits)))
    cache_monomials(circuit, list(range(low_bits)))
    cached = circuit.toffoli

    # 3. 輸出位元模掉 span，挑出獨立的一組，其他的是它們的 XOR
    outputs = [o for o in range(num_words) if o not in pivots]
    residual = {o: circuit.basis.canonical(table["delta"][o]) for o in outputs}
    independent = Basis()
    basis_outputs = [o for o in outputs if independent.add(residual[o], 1 << o)]
    in_terms_of_basis = _express_in_basis(residual, basis_outputs, outputs)
    set_of = {o: {j for j in basis_outputs if (in_terms_of_basis[o] >> j) & 1} for o in outputs}

    bank, low = address_split(num_vectors, low_bits)
    num_banks, num_cols = int(bank.max()) + 1, 1 << low_bits
    bank_ind = [from_bools(bank == b) for b in range(num_banks)]
    low_ind = [from_bools(low == l) for l in range(num_cols)]
    ctx = {
        "num_cols": num_cols,
        "block_size": block_size,
        "tries": tries,
        "reuse": reuse,
        "block_tries": block_tries,
        "seed": seed,
        # 係數 int 的第 i 位對應 bank i+1 / 欄 i+1（bank 0、欄 0 已被模掉）
        "bank_func": lambda bits_: _sum_of(bank_ind, bits_),
        "low_func": lambda bits_: _sum_of(low_ind, bits_),
    }
    valid = np.zeros((num_banks, num_cols), dtype=bool)
    valid[bank, low] = True
    ctx["valid"] = valid[1:, 1:]
    matrices = [column_matrix(residual[j], bank, low, num_banks, num_cols)[1:, 1:] for j in basis_outputs]
    acc = {o: 0 for o in outputs}
    for mask, a, b, x, y in DECOMPOSERS[method](matrices, ctx):
        factors = product_factors(a, b, x, y, ctx)
        if factors is None:
            continue
        # mask 是 basis 輸出的組合；輸出 o 收到的是 mask 與它的組合的交集的奇偶
        chosen = {basis_outputs[i] for i in bits_of(mask)}
        targets = [o for o in outputs if len(chosen & set_of[o]) % 2]
        f1, f2 = factors
        circuit.product(f1, f2, [words[o] for o in targets])
        for o in targets:
            acc[o] ^= f1 & f2

    # 4. 線性剩餘、反算、還原 kernel
    for o in outputs:
        circuit.add_linear(table["delta"][o] ^ acc[o], words[o])
    circuit.uncompute_all()
    circuit.ops += kernel_ops[::-1]
    circuit.stats = {
        "toffoli": circuit.toffoli,
        "cached": cached,
        "products": circuit.toffoli - cached,
        "rank": len(basis_outputs),
        "kernel": len(table["kernel"]),
        "ancillas": circuit.max_live,
    }
    return circuit


def _sum_of(indicators, bits_):
    """bits_ 的每個位元 i，把 indicators[i+1] XOR 起來。"""
    out = 0
    for i in bits_of(bits_):
        out ^= indicators[i + 1]
    return out


def _express_in_basis(residual, basis_outputs, outputs):
    """每個輸出的 residual 寫成 basis_outputs 的 residual 的 XOR（int，位元 j 代表 basis 輸出 j）。"""
    basis = Basis()
    for j in basis_outputs:
        basis.add(residual[j], 1 << j)
    return {o: basis.express(residual[o]) for o in outputs}
