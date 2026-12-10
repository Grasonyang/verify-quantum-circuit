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

import numpy as np

from gf2 import Basis, bits_of, from_bools, to_bools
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


def decompose_columns(residual, ctx):
    """最簡單的分解：同一個輸出的欄兩兩配對，每對一個乘積（約 rank/2 個 Toffoli）。

    回傳 list of (f1, f2)：f1·f2 的和，模掉 bank 函數與 low 函數之後等於 residual。
    """
    M = column_matrix(residual, ctx["bank"], ctx["low"], ctx["num_banks"], ctx["num_cols"])
    cols = [l for l in range(1, ctx["num_cols"]) if M[:, l].any()]
    pairs = []
    for i in range(0, len(cols), 2):
        l1 = cols[i]
        A1 = ctx["bank_func"](M[:, l1])
        if i + 1 < len(cols):
            l2 = cols[i + 1]
            A2 = ctx["bank_func"](M[:, l2])
            pairs.append((A1 ^ ctx["delta"][l2], A2 ^ ctx["delta"][l1]))
        else:
            pairs.append((A1, ctx["delta"][l1]))
    return pairs


DECOMPOSERS = {"columns": decompose_columns}


def compile_loader(table, num_vectors, J, brot, low_bits=4, method="columns"):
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

    bank, low = address_split(num_vectors, low_bits)
    num_banks, num_cols = int(bank.max()) + 1, 1 << low_bits
    ctx = {
        "bank": bank,
        "low": low,
        "num_banks": num_banks,
        "num_cols": num_cols,
        "bank_func": lambda column: from_bools(column[bank].astype(bool)),
        "delta": [from_bools(low == l) for l in range(num_cols)],
    }
    decompose = DECOMPOSERS[method]
    acc = {o: 0 for o in outputs}
    for j in basis_outputs:
        targets = [o for o in outputs if (in_terms_of_basis[o] >> j) & 1]
        for f1, f2 in decompose(residual[j], ctx):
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


def _express_in_basis(residual, basis_outputs, outputs):
    """每個輸出的 residual 寫成 basis_outputs 的 residual 的 XOR（int，位元 j 代表 basis 輸出 j）。"""
    basis = Basis()
    for j in basis_outputs:
        basis.add(residual[j], 1 << j)
    return {o: basis.express(residual[o]) for o in outputs}
