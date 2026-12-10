"""ANGLE_k loader 電路的「積木」：追蹤每個 qubit 是位址的哪個函數，並產生閘。

一個 loader 是 XOR oracle |a>|z> -> |a>|z XOR delta(a)>。這裡的做法（和公開 loader 同一類）：

  1. 快取 feature：把 AND（一個 Toffoli）算進 ancilla，讓更多位址函數變成「現有 qubit 的 XOR」。
  2. 乘積：CCX(qa, qb, word)，qa、qb 是 feature 的 XOR（先用 CX 疊在 qa、qb 上，用完再還原），
     一個 Toffoli 把 u·v 加進一組 word 位元（先 CX 扇出、CCX、再扇出一次）。
  3. 線性剩餘：每個 word 位元還差的部分，一定在 feature 的 span 裡，用 CX / X 補上（不花 Toffoli）。
  4. 反算 ancilla：HMR 量測 + 依結果做 CZ 修正相位（measurement-based uncompute，不花 Toffoli）。

函數一律存成 int（gf2.py）：第 a 個位元是位址 a 上的值，只看 a < num_vectors。
"""

from dataclasses import dataclass, field

from gf2 import Basis, bits_of


@dataclass
class Feature:
    """一個可以拿來做 XOR 的 qubit：它在每個位址上的值是 func。"""

    qubit: int | None  # None 代表常數 1（用 X 閘實現）
    func: int
    recipe: tuple | None = None  # ancilla AND 的 (prepare 閘, qa, qb)，反算時用


@dataclass
class LoaderCircuit:
    """一個 loader 的閘序列與 qubit 配置。"""

    num_vectors: int
    selection: list
    words: list  # word_j 的 qubit，攤平成 J * brot 個（word_0 的 bit 0 在最前）
    ancillas: list
    ops: list = field(default_factory=list)
    features: list = field(default_factory=list)
    basis: Basis = field(default_factory=Basis)
    free_ancillas: list = field(default_factory=list)
    toffoli: int = 0
    max_live: int = 0

    def __post_init__(self):
        self.ones = (1 << self.num_vectors) - 1
        self.free_ancillas = list(reversed(self.ancillas))
        self._add_feature(Feature(None, self.ones))
        for i, q in enumerate(self.selection):
            self._add_feature(Feature(q, self.address_bit(i)))

    # ---- 位址函數 ----

    def address_bit(self, i):
        """位址第 i 位（little endian）的函數。"""
        value = 0
        for a in range(self.num_vectors):
            if (a >> i) & 1:
                value |= 1 << a
        return value

    # ---- feature 與 span ----

    def _add_feature(self, feature):
        idx = len(self.features)
        self.features.append(feature)
        return self.basis.add(feature.func, 1 << idx)

    def add_free_feature(self, qubit, func):
        """不花 Toffoli 的 feature（例如 word 暫存器裡兩個方向都一樣的組合）。"""
        return self._add_feature(Feature(qubit, func))

    def in_span(self, func):
        return self.basis.contains(func)

    def expression(self, func):
        """func 寫成 feature qubit 的 XOR：回傳 (qubit 集合, 是否再加常數 1)。"""
        tag = self.basis.express(func)
        qubits, const = set(), False
        for idx in bits_of(tag):
            q = self.features[idx].qubit
            if q is None:
                const = not const
            else:
                qubits ^= {q}
        return qubits, const

    # ---- 閘 ----

    def _prepare(self, f1, f2):
        """把 f1 疊到某個 qubit qa、f2 疊到另一個 qubit qb；回傳 (閘, qa, qb)。閘倒過來做就還原。"""
        s1, c1 = self.expression(f1)
        s2, c2 = self.expression(f2)
        if not s1 or not s2:
            raise ValueError("AND 的兩個輸入都不能是常數")
        for qa in sorted(s1):
            shared = qa in s2
            rest2 = (s1 ^ s2) if shared else set(s2)
            rest2.discard(qa)
            if rest2:
                break
        else:
            raise ValueError("AND 的兩個輸入相同（u·u 是線性的，不需要 Toffoli）")
        qb = min(rest2)
        ops = [("CX", q, qa) for q in sorted(s1) if q != qa]
        if c1:
            ops.append(("X", qa))
        ops += [("CX", q, qb) for q in sorted(rest2) if q != qb]
        if shared:
            ops.append(("CX", qa, qb))
        if c2 ^ (c1 if shared else False):
            ops.append(("X", qb))
        return ops, qa, qb

    def cache_and(self, f1, f2):
        """在新的 ancilla 算 f1·f2（一個 Toffoli），變成新的 feature。回傳是否增加了 span。"""
        if not self.free_ancillas:
            raise RuntimeError("ancilla 用完了")
        pre, qa, qb = self._prepare(f1, f2)
        q = self.free_ancillas.pop()
        self.ops += pre + [("CCX", qa, qb, q)] + pre[::-1]
        self.toffoli += 1
        self.max_live = max(self.max_live, len(self.ancillas) - len(self.free_ancillas))
        return self._add_feature(Feature(q, f1 & f2, (pre, qa, qb)))

    def product(self, f1, f2, targets):
        """把 f1·f2 XOR 進 targets（word qubit 的串列），一個 Toffoli。"""
        if not targets:
            return
        pre, qa, qb = self._prepare(f1, f2)
        fan = [("CX", targets[0], t) for t in targets[1:]]
        self.ops += pre + fan + [("CCX", qa, qb, targets[0])] + fan[::-1] + pre[::-1]
        self.toffoli += 1

    def add_linear(self, func, target):
        """把 func（必須在 span 裡）XOR 進 target，只用 CX / X。"""
        qubits, const = self.expression(func)
        self.ops += [("CX", q, target) for q in sorted(qubits)]
        if const:
            self.ops.append(("X", target))

    def uncompute_all(self):
        """照建立的反序，把 ancilla feature 用 HMR + CZ 反算掉。"""
        for feature in reversed(self.features):
            if feature.recipe is None:
                continue
            pre, qa, qb = feature.recipe
            self.ops += pre + [("HMR", feature.qubit), ("CZ_IF", qa, qb)] + pre[::-1]

    # ---- 輸出 ----

    def to_kmx(self, word_bits, num_words):
        """kickmix 文字格式。registers：selection、word_0 ... word_{J-1}。"""
        lines = []
        for q in self.selection:
            lines.append(f"APPEND_TO_REGISTER q{q} r0")
        lines.append('REGISTER r0 "selection"')
        for j in range(num_words):
            for b in range(word_bits):
                lines.append(f"APPEND_TO_REGISTER q{self.words[j * word_bits + b]} r{j + 1}")
            lines.append(f'REGISTER r{j + 1} "word_{j}"')
        out = []
        for op in _cancel_pairs(self.ops):
            kind = op[0]
            if kind == "CX":
                out.append(f"CX q{op[1]} q{op[2]}")
            elif kind == "X":
                out.append(f"X q{op[1]}")
            elif kind == "CCX":
                out.append(f"CCX q{op[1]} q{op[2]} q{op[3]}")
            elif kind == "HMR":
                out.append(f"HMR q{op[1]} b0")
            elif kind == "CZ_IF":
                out.append(f"CZ q{op[1]} q{op[2]} if b0")
            else:
                raise ValueError(kind)
        return "\n".join(lines + out) + "\n"


def _cancel_pairs(ops):
    """相鄰兩個一樣的 CX / X 互相抵消（prepare 還原後馬上又 prepare 時很常見）。"""
    out = []
    for op in ops:
        if out and out[-1] == op and op[0] in ("CX", "X"):
            out.pop()
        else:
            out.append(op)
    return out
