"""兩份 invsqrt 電路是不是「同一份電路改出來的」？用 Toffoli 乘積指紋比對（issue #55）。

想法：
  每個 Toffoli（CCX／CSWAP）都在算一個「乘積」：兩個控制 qubit 的 AND。
  這個乘積是輸入 x 的函數。拿同一批取樣的 x 去跑兩份電路，把每個 Toffoli 的乘積
  在各個 x 上的值（一串 0/1）做成指紋（hash）。

  - 如果 B 只是把 A 的 qubit 重新編號、把某些值改成「量測丟掉、之後重算」，
    那 B 的乘積幾乎都會在 A 裡找得到（指紋相同），只是順序與位置不同。
  - 如果 B 是另一支產生器做出來的（加法器形式不同、餘數表示法不同……），
    指紋大多對不上。

  `invsqrt_kmb_diff.py` 比的是指令文字，qubit 一重新編號就全部對不上；
  這支比的是「算了什麼」，不受編號與順序影響。

輸出：
  1. 兩邊各有幾種不同的乘積、共有幾種；用每 shot 執行次數加權後，共有／獨有各多少 Toffoli。
  2. 依 B 的時間順序，每 --step 個 Toffoli 一列：這段共有的比例，以及對應到 A 的哪裡。
  3. 依正規化位移量 k 分組的平均 Toffoli（兩份電路若是同一份改的，各組應該幾乎相同）。

用法：
  .venv/bin/python tools/invsqrt_product_match.py A.kmb B.kmb
  .venv/bin/python tools/invsqrt_product_match.py A.kmb B.kmb --shots 4096 --step 100

限制：
  - 取樣比對（預設 2048 個 x），不是證明。指紋 64 bit，碰撞可忽略。
  - 只追蹤古典值，不追蹤相位；量測結果用亂數，所以「條件裡用到量測結果」的 qubit
    值在兩份電路之間本來就不會一樣（這種乘積會算成獨有）。
  - 乘積的控制若差一個反相（a·b 與 a·¬b），指紋也不同。所以「共有比例低」要搭配
    階段結構、指令數一起判斷，不能單獨當證明。
記憶體 < 200 MB，每份電路約 5 秒。
"""

import argparse
import hashlib
import io

import kickmix as km
import numpy as np

WIDTH = 22
MAX_X = 3 * (2**10 - 2) ** 2  # 題目的 x 上限


def load_lines(path):
    """讀 .kmb／.kmx，回傳指令文字的 list（宣告 register 的行不算）。"""
    circuit = km.Circuit.from_file(str(path))
    text = io.StringIO()
    circuit.to_file(text, format="kmx")
    lines = []
    for line in text.getvalue().splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "REGISTER", "APPEND_TO_REGISTER")):
            continue
        lines.append(line)
    return lines


def parse(line):
    """ "CCX q1 q2 q3 if b7" → ("CCX", ["q1","q2","q3"], 7)。"""
    cond = None
    if " if " in line:
        line, cond = line.rsplit(" if ", 1)
        cond = int(cond[1:])
    parts = line.split()
    return parts[0], parts[1:], cond


class ValueSim:
    """只追蹤古典值的模擬器：每個 qubit 是一個長度 n 的 bool 陣列（n 個取樣 x）。"""

    def __init__(self, n, seed, num_qubits=64):
        rng = np.random.default_rng(seed)
        self.n = n
        self.x = rng.integers(1, MAX_X + 1, size=n)
        self.q = np.zeros((num_qubits, n), dtype=bool)
        for i in range(WIDTH):
            self.q[i] = (self.x >> i) & 1
        self.bits = {}
        # 條件堆疊：PUSH_CONDITION 之後的指令只在 mask 為真的 shot 執行
        self.stack = [np.ones(n, dtype=bool)]
        self.rng = np.random.default_rng(seed + 1)

    def bit(self, i):
        if i not in self.bits:
            self.bits[i] = np.zeros(self.n, dtype=bool)
        return self.bits[i]

    def step(self, line):
        """執行一條指令。回傳 (op, mask, product)：
        mask = 實際執行這條指令的 shot；product = Toffoli 的乘積（其他指令是 None）。"""
        op, args, cond = parse(line)
        mask = self.stack[-1]
        if op == "POP_CONDITION":
            self.stack.pop()
            return op, mask, None
        if cond is not None:
            mask = mask & self.bit(cond)
        if op == "PUSH_CONDITION":
            self.stack.append(mask)
            return op, mask, None
        q = self.q
        qs = [int(t[1:]) for t in args if t[0] == "q"]
        product = None
        if op == "X":
            q[qs[0]] ^= mask
        elif op == "CX":
            q[qs[1]] ^= q[qs[0]] & mask
        elif op == "CCX":
            product = q[qs[0]] & q[qs[1]]
            q[qs[2]] ^= product & mask
        elif op == "SWAP":
            d = (q[qs[0]] ^ q[qs[1]]) & mask
            q[qs[0]] ^= d
            q[qs[1]] ^= d
        elif op == "CSWAP":
            product = (q[qs[1]] ^ q[qs[2]]) & q[qs[0]]
            d = product & mask
            q[qs[1]] ^= d
            q[qs[2]] ^= d
        elif op == "HMR":
            # X 基底量測後歸零：量測結果是亂數，qubit 變 0
            b = self.bit(int(args[1][1:]))
            r = self.rng.integers(0, 2, size=self.n).astype(bool)
            b[mask] = r[mask]
            q[qs[0]] &= ~mask
        elif op == "BIT_INVERT":
            self.bit(int(args[0][1:]))[:] ^= mask
        elif op == "BIT_STORE0":
            self.bit(int(args[0][1:]))[mask] = False
        elif op == "BIT_STORE1":
            self.bit(int(args[0][1:]))[mask] = True
        elif op in ("Z", "CZ", "CCZ", "Z_POW", "NEG"):
            pass  # 只影響相位
        else:
            raise ValueError(f"不認得的指令：{line}")
        return op, mask, product

    def outputs_ok(self):
        """x 還原、其他 qubit 歸零。"""
        x_ok = all((self.q[i] == ((self.x >> i) & 1)).all() for i in range(WIDTH))
        return x_ok and not self.q[WIDTH:].any()


def fingerprint(v):
    return hashlib.blake2b(np.packbits(v).tobytes(), digest_size=8).hexdigest()


def run(path, shots, seed):
    """回傳 (乘積清單 [(指令編號, 指紋, 每 shot 執行次數)], 每個 shot 的 Toffoli 數, 模擬器)。"""
    sim = ValueSim(shots, seed)
    prods = []
    per_shot = np.zeros(shots)
    for i, line in enumerate(load_lines(path)):
        op, mask, product = sim.step(line)
        if op in ("CCX", "CSWAP"):
            prods.append((i, fingerprint(product), float(mask.mean())))
            per_shot += mask
        elif op == "CCZ":
            per_shot += mask
    return prods, per_shot, sim


def shift_k(x):
    """正規化位移量：m = x·4^k 落在 [2^20, 2^22) 的 k。"""
    k = 0
    while x < (1 << 20):
        x <<= 2
        k += 1
    return k


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--shots", type=int, default=2048)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--step", type=int, default=60, help="B 每幾個 Toffoli 印一列")
    args = p.parse_args()

    pa, shots_a, sim_a = run(args.a, args.shots, args.seed)
    pb, shots_b, sim_b = run(args.b, args.shots, args.seed)
    set_a, set_b = {x[1] for x in pa}, {x[1] for x in pb}
    print(f"A = {args.a}\nB = {args.b}")
    print(f"輸出檢查（x 還原、scratch 歸零）：A {sim_a.outputs_ok()}，B {sim_b.outputs_ok()}")
    print(f"不同的乘積：A {len(set_a)} 種，B {len(set_b)} 種，共有 {len(set_a & set_b)} 種")
    for name, prods, other in (("A", pa, set_b), ("B", pb, set_a)):
        shared = sum(x[2] for x in prods if x[1] in other)
        own = sum(x[2] for x in prods if x[1] not in other)
        print(f"  {name}：每 shot Toffoli {shared + own:8.2f}，共有 {shared:8.2f}（{shared / (shared + own):.0%}），獨有 {own:8.2f}")

    where_a = {}
    for i, fp, _ in pa:
        where_a.setdefault(fp, i)
    print(f"\n依 B 的順序，每 {args.step} 個 Toffoli 一列（A 的位置 = 同一個乘積在 A 第一次出現的指令編號）")
    print("      B 的指令範圍   Toffoli/shot  共有比例   對應 A 的指令（10% / 中位 / 90%）")
    for k in range(0, len(pb), args.step):
        seg = pb[k:k + args.step]
        pos = sorted(where_a[x[1]] for x in seg if x[1] in where_a)
        frac = len(pos) / len(seg)
        if pos:
            where = f"{pos[len(pos) // 10]:6d} {pos[len(pos) // 2]:6d} {pos[-1 - len(pos) // 10]:6d}"
        else:
            where = "     —"
        print(f"  {seg[0][0]:6d}–{seg[-1][0]:6d}   {sum(x[2] for x in seg):8.1f}     {frac:5.0%}    {where}")

    print("\n依位移量 k 分組的平均 Toffoli（同一批 x）")
    ks = np.array([shift_k(int(x)) for x in sim_a.x])
    print("   k   shot 數      A         B      B−A")
    for k in sorted(set(ks)):
        sel = ks == k
        a, b = shots_a[sel].mean(), shots_b[sel].mean()
        print(f"  {k:2d}  {sel.sum():6d}  {a:8.2f}  {b:8.2f}  {b - a:+7.2f}")


if __name__ == "__main__":
    main()
