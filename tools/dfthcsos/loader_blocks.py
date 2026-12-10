"""乘積的分解：把幾個輸出位元綁成一個 block，用「bank 線性解」找共用的乘積。

符號（模掉只看 bank、只看 low 的函數之後）：
  輸出 j 是一個 bank × low 矩陣 M_j（bank 1..NB-1、欄 1..W，W = 2^low_bits - 1）。
  一個乘積 (A(a) + L(y)) · (A(b) + L(x)) 加進一組輸出 c（mask），貢獻 c ⊗ (a x^T + b y^T)。

把 block 裡 m 個輸出的同一個 bank 那一列排成 H_b ∈ GF(2)^{m×W}。只要所有 H_b 都落在
S = span{c_i⊗x_i, c_i⊗y_i} 裡，係數就能逐個 bank 線性解出：H_b = Σ a_i[b] c_i⊗x_i + b_i[b] c_i⊗y_i。
所以問題變成：用最少的「c⊗(平面)」張出一個包含 RS = span{H_b} 的空間 S。

貪婪法：Q = RS + S。每一步找一對 c⊗x、c⊗y 都落在 Q 裡、而且在 S 之外獨立（進度 2，沒有浪費）；
找不到時只好加一個「浪費」的方向讓 Q 變大（之後更容易找到進度 2 的配對）。
RS 的維度大約是 bank 數（76），block 的空間是 m·W，m ≈ 6 時一個輸出平均約 6.5 個乘積
（每欄配對的做法是 8 個）。
"""

import random

from gf2 import Basis, bits_of, left_kernel


def kron(c, x, width):
    """c ⊗ x：c 的每個位元 o 放一份 x 在 o*width 的位置。"""
    out = 0
    for o in bits_of(c):
        out |= x << (o * width)
    return out


class BlockSearch:
    """一個 block 的貪婪搜尋。

    rows：每個 bank 的 H_b（int，m*W 位元）。dont_care：同樣長度的 list，標出不存在的位址
    （最後一個 bank 只有前幾欄），這些位元的值隨便，只要 H_b 落在 S + 這些方向 裡就好。
    """

    def __init__(self, rows, m, width, rng, dont_care=None):
        self.m, self.width, self.rng = m, width, rng
        self.rows = rows
        self.dont_care = dont_care or [0] * len(rows)
        self.S = Basis()  # 已選的元素，tag 是元素編號
        self.Q = Basis()  # RS + S；有 don't care 的列先不放，最後不夠再補
        for r, dc in zip(rows, self.dont_care):
            if not dc:
                self.Q.add(r, 0)
        self.elements = []  # (乘積編號, 0 = x 方向 / 1 = y 方向)
        self.products = []  # (c, x, y)

    def deficiency(self):
        return len(self.Q) - len(self.S)

    def _options(self, c):
        """c 的進度：{x : c⊗x ∈ Q} 這個子空間在 S 之外的維度（最多看到 2），以及那些 x。"""
        images = [self.Q.canonical(kron(c, 1 << l, self.width)) for l in range(self.width)]
        xs = left_kernel(images)
        if not xs:
            return 0, []
        mod_s = Basis()
        useful = []
        for x in self.rng.sample(xs, len(xs)):
            if mod_s.add(self.S.canonical(kron(c, x, self.width)), 0):
                useful.append(x)
                if len(useful) == 2:
                    break
        return len(useful), useful

    def _add(self, c, x, y):
        """加一個乘積；y = 0 代表只有一個方向（單項乘積 a⊗x）。"""
        for side, v in enumerate((x, y) if y else (x,)):
            vec = kron(c, v, self.width)
            if not self.S.add(vec, 1 << len(self.elements)):
                raise AssertionError("選到的元素和 S 相依")
            self.Q.add(vec, 0)
            self.elements.append((len(self.products), side))
        self.products.append((c, x, y))

    def _independent_random(self, c, avoid=()):
        """隨機一個 x，使 c⊗x 與 S（和 avoid 裡的向量）獨立。"""
        trial = self.S.copy()
        for v in avoid:
            trial.add(v, 0)
        for _ in range(200):
            x = self.rng.randrange(1, 1 << self.width)
            if not trial.contains(kron(c, x, self.width)):
                return x
        return None

    def _score(self):
        """之後還有多少進度 2 的選擇（向前看一步用）。"""
        return sum(1 for c in range(1, 1 << self.m) if self._options(c)[0] == 2)

    def step(self, lookahead=6):
        masks = list(range(1, 1 << self.m))
        self.rng.shuffle(masks)
        best1 = None
        for c in masks:
            progress, xs = self._options(c)
            if progress == 2:
                self._add(c, xs[0], xs[1])
                return 2
            if progress == 1 and best1 is None:
                best1 = (c, xs[0])
        # 沒有進度 2：加一個浪費的方向；試幾個候選，挑之後進度 2 選擇最多的
        candidates = []
        for _ in range(lookahead):
            if best1 is not None:
                c, x = best1
                y = self._independent_random(c, [kron(c, x, self.width)])
            else:
                c = self.rng.choice(masks)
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
            score = self._score()
            self.S, self.Q, self.elements, self.products = saved
            if score > best_score:
                best, best_score = cand, score
        self._add(*best)
        return 1 if best1 is not None else 0

    def _with_dont_care(self, dc):
        """S 加上 dc 的各個位元方向（tag 放在元素編號之後，解係數時丟掉）。"""
        basis = self.S.copy()
        for i in bits_of(dc):
            basis.add(1 << i, 1 << (len(self.elements) + i))
        return basis

    def run(self):
        while True:
            while self.deficiency() > 0:
                self.step()
            missing = [r for r, dc in zip(self.rows, self.dont_care)
                       if dc and not self._with_dont_care(dc).contains(r)]
            if not missing:
                return self.products
            self.Q.add(missing[0], 0)  # 這一列靠 don't care 蓋不住，當一般的列處理

    def coefficients(self):
        """每個 bank 的 H_b 寫成元素的組合：回傳 (a, b) 兩個 list，a[i] 是乘積 i 在各 bank 的係數（int）。"""
        n = len(self.products)
        a, b = [0] * n, [0] * n
        keep = (1 << len(self.elements)) - 1
        for bank, (row, dc) in enumerate(zip(self.rows, self.dont_care)):
            tag = self._with_dont_care(dc).express(row) & keep
            for e in bits_of(tag):
                i, side = self.elements[e]
                if side == 0:
                    a[i] |= 1 << bank
                else:
                    b[i] |= 1 << bank
        return a, b


def search_block(rows, m, width, seed, dont_care=None):
    """跑一次貪婪，回傳 list of (c, x, y, a, b)。a、b 是 bank 係數（int，第 i 位是 rows[i] 那個 bank）。"""
    search = BlockSearch(rows, m, width, random.Random(seed), dont_care)
    search.run()
    a, b = search.coefficients()
    return [(c, x, y, a[i], b[i]) for i, (c, x, y) in enumerate(search.products)]
