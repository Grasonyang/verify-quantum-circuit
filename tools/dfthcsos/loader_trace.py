"""拆解一個 ANGLE_k 電路（公開的或自己編的）：逐閘追蹤每個 qubit 是位址的哪個函數（issue #11 第三輪）。

用法：
    .venv/bin/python tools/dfthcsos/loader_trace.py --loaders <資料夾> --words <submission.npz> --k 3 [--low-bits 4]

印出：
  * 每個 CCX 的分類：目標（w = word、n = 新的 ancilla、a = 已有值的 ancilla）、兩個因子與乘積的「張量秩」
    （位址拆成 bank × low 的矩陣，模掉只看 bank、只看 low 的函數之後的 GF(2) 秩；0 = 純 bank + low 函數）；
  * 事件順序（n / w / a / H = HMR 反算，run-length 壓縮）：看得出快取怎麼滑動；
  * 因子的張量部分落在哪些 low 欄（low 欄的聯集）。
最後一個 bank 不完整，算秩時不算它。
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loader_table  # noqa: E402
from gf2 import Basis, to_bools  # noqa: E402

import kickmix as km  # noqa: E402


def trace(path, table, num_vectors, num_words):
    """模擬一個 loader 的正向（word 暫存器一開始裝 batch[k-1]），回傳事件 list 與最後 word 是否正確。

    事件：("CCX", 目標 qubit, f1, f2, 目標原本的值) 或 ("HMR", qubit)。
    """
    sel_bits = (num_vectors - 1).bit_length()
    func = {}
    for i in range(sel_bits):
        func[i] = sum(1 << a for a in range(num_vectors) if (a >> i) & 1)
    for j in range(num_words):
        func[sel_bits + j] = table["incoming"][j]
    ones = (1 << num_vectors) - 1
    events = []
    for line in str(km.Circuit.from_file(path)).splitlines():
        parts = line.split()
        gate, qubits = parts[0], [int(p[1:]) for p in parts[1:] if p.startswith("q")]
        if gate == "CX":
            func[qubits[1]] = func.get(qubits[1], 0) ^ func.get(qubits[0], 0)
        elif gate == "X":
            func[qubits[0]] = func.get(qubits[0], 0) ^ ones
        elif gate == "CCX":
            f1, f2 = func.get(qubits[0], 0), func.get(qubits[1], 0)
            events.append(("CCX", qubits[2], f1, f2, func.get(qubits[2], 0)))
            func[qubits[2]] = func.get(qubits[2], 0) ^ (f1 & f2)
        elif gate == "HMR":
            events.append(("HMR", qubits[0]))
            func[qubits[0]] = 0
    ok = all(func[sel_bits + j] == table["incoming"][j] ^ table["delta"][j] for j in range(num_words))
    return events, ok


def tensor_part(func, num_vectors, low_bits):
    """位址函數 → bank × low 矩陣模掉列常數與欄常數（不含不完整的最後一個 bank）。"""
    a = np.arange(num_vectors)
    bank, low = a >> low_bits, a & ((1 << low_bits) - 1)
    F = np.zeros((int(bank.max()) + 1, 1 << low_bits), dtype=np.uint8)
    F[bank, low] = to_bools(func, num_vectors)
    M = F ^ F[:, :1] ^ F[:1, :] ^ F[0, 0]
    return M[:-1]


def _row_basis(M):
    """矩陣各列（int，第 l 位 = 欄 l）張成的空間的基底。"""
    basis = Basis()
    for row in M:
        v = 0
        for l in np.nonzero(row)[0]:
            v |= 1 << int(l)
        basis.add(v, 0)
    return basis


def classify(events, num_vectors, low_bits, first_ancilla):
    """每個 CCX → (目標種類, 因子 1 秩, 因子 2 秩, 乘積秩)；另外回傳因子張量部分用到的 low 欄。"""
    rows, columns = [], 0
    for e in events:
        if e[0] != "CCX":
            continue
        _, target, f1, f2, before = e
        kind = "w" if target < first_ancilla else ("n" if before == 0 else "a")
        ranks = []
        for i, f in enumerate((f1, f2, f1 & f2)):
            basis = _row_basis(tensor_part(f, num_vectors, low_bits))
            ranks.append(len(basis))
            if i < 2:  # 只看因子
                for v, _ in basis.rows.values():
                    columns |= v
        rows.append((kind, *ranks))
    return rows, columns


def pattern(events, first_ancilla):
    """事件順序的 run-length 字串。"""
    seq = []
    for e in events:
        if e[0] == "HMR":
            seq.append("H")
        else:
            seq.append("w" if e[1] < first_ancilla else ("n" if e[4] == 0 else "a"))
    out, i = [], 0
    while i < len(seq):
        j = i
        while j < len(seq) and seq[j] == seq[i]:
            j += 1
        out.append(f"{seq[i]}{j - i}")
        i = j
    return " ".join(out)


def main():
    parser = argparse.ArgumentParser(description="拆解 ANGLE_k 電路的乘積結構")
    parser.add_argument("--loaders", type=Path, required=True, help="含 angle_k_*.kmb 的資料夾")
    parser.add_argument("--words", type=Path, required=True, help="這組 loader 的 angle_words（npz）")
    parser.add_argument("--k", type=int, nargs="+", required=True)
    parser.add_argument("--low-bits", type=int, default=4)
    parser.add_argument("--J", type=int, default=5)
    parser.add_argument("--brot", type=int, default=7)
    args = parser.parse_args()
    with np.load(args.words, allow_pickle=False) as data:
        words = np.array(data["angle_words"], dtype=np.int64)
    tables = loader_table.loader_tables(words, args.J, args.brot)
    num_vectors = words.shape[0]
    num_words = args.J * args.brot
    first_ancilla = (num_vectors - 1).bit_length() + num_words
    for k in args.k:
        events, ok = trace(args.loaders / f"angle_k_{k}.kmb", tables[k], num_vectors, num_words)
        rows, columns = classify(events, num_vectors, args.low_bits, first_ancilla)
        print(f"loader {k}：{len(rows)} 個 CCX，word 正確 {ok}")
        for (kind, r1, r2, rp), n in Counter(rows).most_common():
            print(f"  {kind} 因子秩 {r1}, {r2} → 乘積秩 {rp}：{n}")
        print(f"  因子張量部分用到的 low 欄：{[l for l in range(1 << args.low_bits) if (columns >> l) & 1]}")
        print(f"  順序：{pattern(events, first_ancilla)}")


if __name__ == "__main__":
    main()
