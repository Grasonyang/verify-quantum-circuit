"""三角形 block 分解：後面的 block 免費吸收前面 block 的乘積，吸收有兩種（列方向、欄方向）。

這是從公開 wired loader 的乾淨欄逆推出來的做法（見 ab_structure.py）：
  公開的 117 個乘積 = 第一個 block（8 個輸出，約 42 個）+ 第二個 block（7 個輸出，約 37 個）
  + 第三個 block（8 個輸出，39 個）；第三個 block 的 low 只剩 11 維。

符號：輸出 j 是 bank × low 的矩陣 M_j；乘積 i 的矩陣 P_i = a_i x_i^T + b_i y_i^T（秩 ≤ 2）。
乘積的 CCX 目標可以用 CX 扇出，所以把 P_i 多加進別的輸出不花 Toffoli：M_j ← M_j + Σ_{i∈s_j} P_i。
一個 block 開始前，替它的每個輸出選 s_j（前面有 n 個乘積就有 n 個自由位元），兩種用法：
  * 列方向（舊的 loader_reuse 就有）：選 bank 的組合 z，要求 z^T M_j = 0。每個 z 花 W 個位元（W = low 維度），
    block 的列空間少 1 維。
  * 欄方向（新的）：選一個 low 方向 d，要求 block 裡每個輸出都有 M_j d = 0。每個 d 花「bank 數」個位元，
    之後這個 block 的 low 只剩 W-1 維，整個 block 的空間少「輸出數」維。
兩種條件對 s_j 都是線性的，每個輸出各自解。之後交給 loader_blocks.search_block 找乘積。

介面和 loader_synth 的 decompose_* 一樣：decompose(matrices, ctx) → [(mask, a, b, x, y), ...]。
ctx 多兩個鍵："plan"（每個 block 幾個輸出）、"seed"。
"""
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
from gf2 import Basis, bits_of  # noqa: E402
import loader_blocks  # noqa: E402


def _bits(values):
    out = 0
    for i in np.nonzero(values)[0]:
        out |= 1 << int(i)
    return out


def _par(x):
    return bin(x).count("1") & 1


def _prow(product, row):
    """乘積 [mask, a, b, x, y] 在第 row 個 bank 的那一列（low 位元）。"""
    _, a, b, x, y = product
    return (x if (a >> row) & 1 else 0) ^ (y if (b >> row) & 1 else 0)


def _drop(v, p):
    """拿掉第 p 個位元。"""
    return (v & ((1 << p) - 1)) | ((v >> (p + 1)) << p)


def _insert(v, p, bit):
    """在第 p 個位置插入一個位元。"""
    return (v & ((1 << p) - 1)) | (bit << p) | ((v >> p) << (p + 1))


class AvoidSearch(loader_blocks.BlockSearch):
    """和 loader_blocks.BlockSearch 一樣的貪婪，但盡量不選「整個平面都垂直於 avoid 裡某個 d」的乘積。

    那種乘積對 d 的欄方向吸收沒有用（P_i d = 0），後面的 block 就湊不滿 bank 數個獨立的方程。
    """

    def __init__(self, rows, m, width, rng, dont_care=None, avoid=()):
        super().__init__(rows, m, width, rng, dont_care)
        self.avoid = list(avoid)

    def _dead(self, x, y):
        return any(not _par(x & d) and not _par(y & d) for d in self.avoid)

    def _options(self, c):
        progress, xs = super()._options(c)
        if progress == 2 and self._dead(xs[0], xs[1]):
            return 0, []
        return progress, xs

    def _independent_random(self, c, avoid=()):
        for _ in range(8):
            x = super()._independent_random(c, avoid)
            if x is None or all(_par(x & d) for d in self.avoid):
                return x
        return x


def search_block(rows, m, width, seed, dont_care=None, avoid=()):
    search = AvoidSearch(rows, m, width, random.Random(seed), dont_care, avoid)
    search.run()
    a, b = search.coefficients()
    return [(c, x, y, a[i], b[i]) for i, (c, x, y) in enumerate(search.products)]


def _reduce_dirs(dirs, dc_common):
    """依序把每個 d 換成「拿掉一個位元」的座標。回傳 [(d 在當時座標下的值, p)]，做不到（d 碰不到 don't care）回傳 None。"""
    out = []
    cur = list(dirs)
    dcc = dc_common
    while cur:
        d = cur.pop(0)
        cand = [p for p in bits_of(d) if (dcc >> p) & 1] if dc_common else bits_of(d)
        if not cand:
            return None
        p = cand[0]
        out.append((d, p))
        nxt = []
        for d2 in cur:
            if (d2 >> p) & 1:
                d2 ^= d
            nxt.append(_drop(d2, p))
        cur = nxt
        dcc = _drop(dcc, p)
    return out


def _hits_dc(d, dirs, dc_common):
    return _reduce_dirs(dirs + [d], dc_common) is not None


def absorb(slots, products, width, rows_ok, dirs, zs):
    """每個輸出找 s ⊆ products，使 (M + ΣP) d = 0（d ∈ dirs，只看 rows_ok 的列）且 z^T (M + ΣP) = 0（z ∈ zs）。

    有一個輸出解不出來就回傳 None；否則回傳每個輸出的 s（int，位元 i = 乘積 i）。
    """
    cols = []
    for pr in products:
        v, sh = 0, 0
        for d in dirs:
            for r in rows_ok:
                v |= _par(_prow(pr, r) & d) << sh
                sh += 1
        for z in zs:
            seg = 0
            for r in bits_of(z):
                seg ^= _prow(pr, r)
            v |= seg << sh
            sh += width
        cols.append(v)
    system = Basis()
    for i, v in enumerate(cols):
        system.add(v, 1 << i)
    out = []
    for rows in slots:
        t, sh = 0, 0
        for d in dirs:
            for r in rows_ok:
                t |= _par(rows[r] & d) << sh
                sh += 1
        for z in zs:
            seg = 0
            for r in bits_of(z):
                seg ^= rows[r]
            t |= seg << sh
            sh += width
        rest, tag = system.reduce(t)
        if rest:
            return None
        out.append(tag)
    return out


def decompose(matrices, ctx):
    """matrices：每個獨立輸出一個 (bank 數, W) 的 0/1 矩陣；ctx["valid"]：同形狀，False = 不存在的位址。"""
    plan = ctx["plan"]
    width = matrices[0].shape[1]
    nrows = matrices[0].shape[0]
    valid = ctx["valid"]
    rng = random.Random(ctx.get("seed", 0))
    order = list(range(len(matrices)))
    if ctx.get("shuffle", True) and ctx.get("seed", 0):
        rng.shuffle(order)
    dc_full = [_bits(~valid[r]) for r in range(nrows)]
    rows_ok = [r for r in range(nrows) if not dc_full[r]]
    dc_common = 0
    for r in range(nrows):
        dc_common |= dc_full[r]
    products = []
    log = []
    pos = 0
    # 預先選好之後要用的 low 方向；前面的 block 避開「整個平面垂直於它」的乘積
    dlist = []
    while len(dlist) < ctx.get("num_dirs", 1):
        d = rng.randrange(1, 1 << width)
        if _reduce_dirs(dlist + [d], dc_common) is not None:
            dlist.append(d)
    for bi, m in enumerate(plan):
        members = order[pos:pos + m]
        pos += m
        slots = [[_bits(matrices[j][r]) for r in range(nrows)] for j in members]
        n = len(products)
        dirs, zs, sol = [], [], None
        if n and ctx.get("col_absorb", True):
            for d in dlist:
                if n < (len(dirs) + 1) * len(rows_ok) or len(dirs) >= width - 3:
                    break
                if _reduce_dirs(dirs + [d], dc_common) is None:
                    continue
                trial = absorb(slots, products, width, rows_ok, dirs + [d], [])
                if trial is not None:
                    dirs.append(d)
                    sol = trial
        if n and ctx.get("row_absorb", True):
            k_max = max(0, (n - len(dirs) * len(rows_ok)) // (width - len(dirs))) + 1
            for _ in range(3 * k_max):
                if len(zs) >= k_max:
                    break
                z = 0
                for r in rows_ok:
                    if rng.random() < 0.5:
                        z |= 1 << r
                trial = absorb(slots, products, width, rows_ok, dirs, zs + [z])
                if trial is not None:
                    zs.append(z)
                    sol = trial
        if sol is not None:
            for o, tag in enumerate(sol):
                for i in bits_of(tag):
                    products[i][0] |= 1 << members[o]
                    for r in range(nrows):
                        slots[o][r] ^= _prow(products[i], r)
        # 欄方向吸收過的 d：把 low 座標換成 d^⊥ 的座標（拿掉 d 的一個位元 p；p 選在 don't care 上）
        drops = _reduce_dirs(dirs, dc_common) or []  # (d 在當時座標下的值, p)，依序套用
        w = width
        dc = list(dc_full)
        for d, p in drops:
            for o in range(len(slots)):
                for r in range(nrows):
                    v = slots[o][r]
                    if _par(v & d):
                        if not (dc[r] >> p) & 1:
                            raise AssertionError("欄方向吸收之後還有列不垂直於 d")
                        v ^= 1 << p  # 用 don't care 的位元補成垂直
                    slots[o][r] = _drop(v, p)
            dc = [_drop(x, p) for x in dc]
            w -= 1
        avoid = []
        for d0 in dlist:
            if d0 in dirs:
                continue
            red = _reduce_dirs(dirs + [d0], dc_common)
            if red is not None:
                avoid.append(red[-1][0])  # d0 在這個 block 的座標下的樣子
            elif not dirs:
                avoid.append(d0)
        rows, dcs = [], []
        for r in range(nrows):
            row = d_ = 0
            for o in range(len(members)):
                row |= slots[o][r] << (o * w)
                d_ |= dc[r] << (o * w)
            rows.append(row)
            dcs.append(d_)
        best = None
        for t in range(ctx.get("block_tries", 1)):
            found = search_block(rows, len(members), w, seed=ctx.get("seed", 0) * 131 + pos + 1000 * t,
                                 dont_care=dcs, avoid=avoid)
            if best is None or len(found) < len(best):
                best = found
        for c, x, y, a, b in best:
            for d, p in reversed(drops):
                # 插回位元 p：讓向量垂直於 d
                x = _insert(x, p, 0)
                y = _insert(y, p, 0)
                if _par(x & d):
                    x |= 1 << p
                if _par(y & d):
                    y |= 1 << p
            mask = sum(1 << members[o] for o in bits_of(c))
            products.append([mask, a, b, x, y])
        log.append({"outputs": m, "col": len(dirs), "row": len(zs), "products": len(best), "low_dims": w})
    ctx["log"] = log
    return [tuple(p) for p in products]


def check(matrices, valid, products):
    """乘積加起來要等於每個輸出的矩陣（只看存在的位址）。"""
    nrows, width = matrices[0].shape
    for j, M in enumerate(matrices):
        acc = np.zeros((nrows, width), np.uint8)
        for mask, a, b, x, y in products:
            if (mask >> j) & 1:
                for r in range(nrows):
                    v = (x if (a >> r) & 1 else 0) ^ (y if (b >> r) & 1 else 0)
                    for l in bits_of(v):
                        acc[r, l] ^= 1
        if ((acc ^ M) & valid).any():
            return False
    return True
