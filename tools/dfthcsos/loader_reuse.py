"""前面 block 的乘積免費加進後面 block 的輸出（issue #11 第二輪）。

一個乘積的 CCX 目標用 CX 扇出，所以把它多加進幾個輸出不花 Toffoli。乘積 i 在輸出上貢獻的
bank × low 矩陣是 P_i = a_i x_i^T + b_i y_i^T（秩 ≤ 2，bank 係數已經定了）。

後面一個 block 開始之前，挑 s[o] ⊆ {前面的乘積}，把 Σ_{i∈s[o]} P_i 加到輸出 o 上，讓 block 的
列空間 RS（各 bank 那一列排成的空間）維度變小：選 k 個 bank 組合 z_t，要求
    z_t^T (M_o + Σ_{i∈s[o]} P_i) = 0      （每個輸出 o、每個 t）
對固定的 z 這是 s 的線性方程（每個輸出各自解），所以一個個加 z，解得出來就留下。
每個 z 是 W 條方程，前面有 n 個乘積時大約能降 n / W 維。

實測（公開 word 表）：block 法 3,651 → 3,625；省得不多，因為 RS 變小之後 block 的空間相對變大，
貪婪法要先加浪費的方向（見 loader_blocks 的說明）。
"""

from gf2 import Basis, bits_of


def _parity(x):
    return bin(x).count("1") & 1


def _product_row(product, row):
    """乘積 [mask, a, b, x, y] 的矩陣 P 在第 row 個 bank 的那一列（int，low 位元）。"""
    _, a, b, x, y = product
    return (x if (a >> row) & 1 else 0) ^ (y if (b >> row) & 1 else 0)


def _solve(slots, products, zs, width):
    """每個輸出 o 找 s[o] 使 z^T (M_o + Σ P_i) = 0 對所有 z ∈ zs 成立；有一個解不出來就回傳 None。"""
    columns = []
    for product in products:
        _, a, b, x, y = product
        v = 0
        for t, z in enumerate(zs):
            v |= ((x if _parity(z & a) else 0) ^ (y if _parity(z & b) else 0)) << (t * width)
        columns.append(v)
    system = Basis()
    for i, v in enumerate(columns):
        system.add(v, 1 << i)
    solutions = []
    for rows in slots:
        target = 0
        for t, z in enumerate(zs):
            seg = 0
            for r in bits_of(z):
                seg ^= rows[r]
            target |= seg << (t * width)
        rest, tag = system.reduce(target)
        if rest:
            return None
        solutions.append(tag)
    return solutions


def absorb_earlier(slots, members, products, width, skip_rows, rng, max_tries=3):
    """改寫 slots（slots[o][row] = 輸出 members[o] 在 bank row 的那一列），並更新 products 的 mask。

    skip_rows：有 don't care 的列（不存在的位址），不放進 z。回傳降了幾維。
    """
    usable = [r for r in range(len(slots[0])) if r not in skip_rows]
    k_max = len(products) // width + 2
    zs, solutions = [], None
    for _ in range(k_max * max_tries):
        if len(zs) >= k_max:
            break
        z = 0
        for r in usable:
            if rng.random() < 0.5:
                z |= 1 << r
        trial = _solve(slots, products, zs + [z], width)
        if trial is not None:
            zs.append(z)
            solutions = trial
    if not zs:
        return 0
    for o, tag in enumerate(solutions):
        for i in bits_of(tag):
            products[i][0] |= 1 << members[o]
            for r in range(len(slots[o])):
                slots[o][r] ^= _product_row(products[i], r)
    return len(zs)
