"""大 block 的乘積分解：欄數 W 小（low 3 位元，W = 7）時，整個 loader 的輸出放進同一個 block。

loader_blocks.BlockSearch 是逐一列舉輸出組合 c（2^m 個），m 大就做不到。這裡反過來：
列舉 low 係數的平面 {x1, x2}（W = 7 時只有 2,667 個），對每個平面解出
「c ⊗ x1、c ⊗ x2 都落在 Q 裡」的 c，這是一個線性子空間：
    c ⊗ x ∈ Q  ⇔  Σ_o c_o · canon(e_o ⊗ x) = 0，而 canon 對 x 也是線性的。
所以每一步只要算 m·W 個 canon(e_o ⊗ e_l)，其他都是 XOR。

計數：bank 數 R = 152、m = 30 個輸出時，block 空間 210 維、RS 約 152 維，
約 95 個乘積（每個輸出約 3.2 個），和公開 loader 的 group 開頭（95）一樣。
"""

import random

from gf2 import Basis, bits_of, left_kernel
from loader_blocks import BlockSearch, kron


class BigBlockSearch(BlockSearch):
    """狀態和 BlockSearch 相同（S、Q、elements、products），只換掉找下一個乘積的方法。"""

    def _unit_images(self):
        """unit[l][o] = canon(e_o ⊗ e_l mod Q)。"""
        return [[self.Q.canonical(kron(1 << o, 1 << l, self.width)) for o in range(self.m)]
                for l in range(self.width)]

    def _c_space(self, xs, unit):
        """{c : 對每個 x ∈ xs，c ⊗ x ∈ Q} 的基底。"""
        shift = self.m * self.width + 1
        combined = [0] * self.m
        for t, x in enumerate(xs):
            for l in bits_of(x):
                row = unit[l]
                for o in range(self.m):
                    combined[o] ^= row[o] << (t * shift)
        return left_kernel(combined)

    def _sample(self, basis, count):
        """子空間裡的幾個非零向量（小的就全列）。"""
        if not basis:
            return []
        if len(basis) <= 4:
            out = []
            for mask in range(1, 1 << len(basis)):
                c = 0
                for i in bits_of(mask):
                    c ^= basis[i]
                out.append(c)
            return out
        out = set()
        for _ in range(count):
            c = 0
            for b in basis:
                if self.rng.random() < 0.5:
                    c ^= b
            if c:
                out.add(c)
        return list(out)

    def _progress_options(self, limit=200):
        """進度 2 的 (c, x1, x2) 與進度 1 的 (c, x)。"""
        unit = self._unit_images()
        single = {}
        for x in range(1, 1 << self.width):
            cs = self._c_space([x], unit)
            if cs:
                single[x] = cs
        two, one = [], []
        xs = sorted(single)
        for i, x1 in enumerate(xs):
            for x2 in xs[i + 1:]:
                if (x1 ^ x2) < x2:
                    continue  # 每個平面 {x1, x2, x1^x2} 只看一次
                for c in self._sample(self._c_space([x1, x2], unit), 8):
                    mod_s = Basis()
                    if all(mod_s.add(self.S.canonical(kron(c, x, self.width)), 0) for x in (x1, x2)):
                        two.append((c, x1, x2))
                        if len(two) >= limit:
                            return two, one
        for x, cs in single.items():
            for c in self._sample(cs, 4):
                if not self.S.contains(kron(c, x, self.width)):
                    one.append((c, x))
        return two, one

    def step(self, lookahead=4):
        two, one = self._progress_options()
        if two:
            self._add(*self.rng.choice(two))
            return 2
        # 沒有進度 2：加一個浪費的方向，挑之後進度 2 選擇最多的候選
        candidates = []
        for _ in range(lookahead):
            if one:
                c, x = self.rng.choice(one)
                y = self._independent_random(c, [kron(c, x, self.width)])
            else:
                c = self.rng.randrange(1, 1 << self.m)
                x = self._independent_random(c)
                y = None if x is None else self._independent_random(c, [kron(c, x, self.width)])
            if x is not None:
                candidates.append((c, x, y or 0))
        if not candidates:
            raise RuntimeError("找不到可以加的元素")
        best, best_score = None, -1
        for cand in candidates:
            saved = (self.S.copy(), self.Q.copy(), list(self.elements), list(self.products))
            self._add(*cand)
            score = len(self._progress_options(limit=50)[0])
            self.S, self.Q, self.elements, self.products = saved
            if score > best_score:
                best, best_score = cand, score
        self._add(*best)
        return 1 if one else 0


def search_big_block(rows, m, width, seed, dont_care=None):
    """跑一次大 block 貪婪，回傳 list of (c, x, y, a, b)（格式同 loader_blocks.search_block）。"""
    search = BigBlockSearch(rows, m, width, random.Random(seed), dont_care)
    search.run()
    a, b = search.coefficients()
    return [(c, x, y, a[i], b[i]) for i, (c, x, y) in enumerate(search.products)]
