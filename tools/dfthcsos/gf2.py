"""GF(2) 線性代數的小工具：向量用 Python int 當位元集合。

loader 編譯器把「位址的布林函數」存成 int：第 a 個位元是位址 a 上的值。
XOR 就是相加，所以「某個函數能不能由已有的 qubit 用 CX 組出來」就是一個線性相依的問題。
"""

import numpy as np


def from_bools(bits):
    """bool 陣列（第 a 個元素是位址 a 的值）→ int。"""
    packed = np.packbits(np.asarray(bits, dtype=bool), bitorder="little")
    return int.from_bytes(packed.tobytes(), "little")


def to_bools(value, length):
    """int → 長度 length 的 bool 陣列。"""
    raw = value.to_bytes((length + 7) // 8, "little")
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")[:length].astype(bool)


class Basis:
    """一組線性獨立的向量，每個向量帶一個 tag（int，記錄它是哪些「來源」的 XOR）。

    reduce(v) 回傳 (餘數, tag)：餘數是 0 時，v 就等於 tag 裡那些來源的 XOR。
    """

    def __init__(self):
        self.rows = {}  # 最高位元 → (向量, tag)

    def __len__(self):
        return len(self.rows)

    def reduce(self, vector, tag=0):
        while vector:
            top = vector.bit_length() - 1
            row = self.rows.get(top)
            if row is None:
                return vector, tag
            vector ^= row[0]
            tag ^= row[1]
        return 0, tag

    def add(self, vector, tag):
        """加入一個向量；線性相依（加不進去）時回傳 False。"""
        vector, tag = self.reduce(vector, tag)
        if not vector:
            return False
        self.rows[vector.bit_length() - 1] = (vector, tag)
        return True

    def canonical(self, vector):
        """vector 模掉 span 之後的唯一代表：不含任何 pivot 位元。"""
        out = 0
        while vector:
            top = vector.bit_length() - 1
            row = self.rows.get(top)
            if row is None:
                out |= 1 << top
                vector ^= 1 << top
            else:
                vector ^= row[0]
        return out

    def contains(self, vector):
        return self.reduce(vector)[0] == 0

    def express(self, vector):
        """vector 是哪些來源的 XOR（tag）；不在 span 裡就丟 ValueError。"""
        rest, tag = self.reduce(vector)
        if rest:
            raise ValueError("向量不在 span 裡")
        return tag

    def copy(self):
        other = Basis()
        other.rows = dict(self.rows)
        return other


def bits_of(tag):
    """tag 裡為 1 的位置（由小到大）。"""
    out = []
    while tag:
        low = tag & -tag
        out.append(low.bit_length() - 1)
        tag ^= low
    return out


def left_kernel(vectors):
    """回傳所有 λ（int，λ 的第 i 位對應 vectors[i]），使得 XOR_{i in λ} vectors[i] = 0。

    結果是約化過的一組基底：每個 λ 有一個專屬的 pivot（它的最低位），其他 λ 都不含這個位置。
    """
    basis = Basis()
    kernel = []
    for i, v in enumerate(vectors):
        rest, tag = basis.reduce(v, 1 << i)
        if rest:
            basis.rows[rest.bit_length() - 1] = (rest, tag)
        else:
            kernel.append(tag)
    # 約化：每個 λ 的 pivot 是它最大的索引（造成相依的那個 i），
    # 前面的 λ 只含更小的索引，所以由前往後消掉前面的 pivot 即可
    reduced = []
    for lam in kernel:
        for other in reduced:
            if (lam >> (other.bit_length() - 1)) & 1:
                lam ^= other
        reduced.append(lam)
    return reduced
