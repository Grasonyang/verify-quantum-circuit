"""比對上游釋出的 .kmx 階段與 .kmb 電路的一段指令（issue #14）。

用途：確認 d856de9b 的某一段是不是原封不動來自上游（例如 4b572141 的 decoder 階段），
以及兩邊差在哪裡。只比指令種類與 qubit（古典 bit 的編號在不同 selector 之間會不同）。

做法：兩邊一起往前走；遇到不同時，往前找最小的位移 (a, b)，讓之後連續 12 個指令又對得上，
這一段就記成一個差異（兩邊指令一樣只是順序不同的，算成「換順序」）。

用法（ulimit -v 4194304；一個階段 1,200 萬個指令約用 1–2 GB）：
    python tools/dqi_kmx_diff.py <dqi.kmb> <stage.kmx.xz> --start 82247929
"""

from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kmb_edit import Ops, decode  # noqa: E402
from kmb_stream import OP_NAMES, Kmb  # noqa: E402
from kmx_stream import read_ops  # noqa: E402

SYNC = 12          # 連續幾個指令相同才算重新對上
MAX_SHIFT = 400    # 最多往前找多遠


def keys(ops: Ops) -> np.ndarray:
    """每個指令壓成一個整數：種類 + 三個 qubit。"""
    q = ops.q + 1
    return (ops.types.astype(np.int64) << 48) | (q[:, 0] << 32) | (q[:, 1] << 16) | q[:, 2]


def show(ops: Ops, i: int) -> str:
    qs = [x for x in ops.q[i].tolist() if x >= 0]
    return f"{OP_NAMES.get(int(ops.types[i]), hex(int(ops.types[i])))} {qs}"


def diff(A: Ops, B: Ops):
    """回傳 (A 的位置, B 的位置, A 這段, B 這段) 的清單，以及最後對到哪裡。"""
    ka, kb = keys(A), keys(B)
    i = j = 0
    hunks = []
    while i < len(A) and j < len(B):
        n = min(len(A) - i, len(B) - j)
        neq = np.flatnonzero(ka[i:i + n] != kb[j:j + n])
        if len(neq) == 0:
            i += n
            j += n
            break
        i += int(neq[0])
        j += int(neq[0])
        found = None
        for s in range(1, MAX_SHIFT):
            for a in range(s + 1):
                b = s - a
                if (i + a + SYNC <= len(A) and j + b + SYNC <= len(B)
                        and (ka[i + a:i + a + SYNC] == kb[j + b:j + b + SYNC]).all()):
                    found = (a, b)
                    break
            if found:
                break
        if found is None:
            print(f'對不上了：A {i}、B {j}', file=sys.stderr)
            break
        a, b = found
        hunks.append((i, j, [show(A, k) for k in range(i, i + a)], [show(B, k) for k in range(j, j + b)]))
        i += a
        j += b
    return hunks, i, j


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('kmb', type=Path)
    parser.add_argument('kmx', type=Path)
    parser.add_argument('--start', type=int, required=True, help='這個階段在 .kmb 裡從第幾個指令開始')
    parser.add_argument('--slack', type=int, default=2_000_000, help='.kmb 那邊多讀幾個指令')
    args = parser.parse_args()
    B = Ops.concat(list(read_ops(args.kmx)))
    kmb = Kmb(args.kmb)
    stop = min(args.start + len(B) + args.slack, kmb.num_ops)
    A = decode(next(kmb.chunks(stop - args.start, start=args.start, stop=stop)))
    hunks, i, j = diff(A, B)
    kinds = collections.Counter()
    for pa, pb, da, db in hunks:
        if sorted(da) == sorted(db):
            kinds['換順序'] += 1
            continue
        kinds['不同'] += 1
        print(f'kmb {args.start + pa}（階段第 {pb} 行）：kmb {da}  |  kmx {db}')
    print(f'階段 {len(B):,} 個指令；對到 kmb {args.start + i:,}、階段 {j:,}；差異 {dict(kinds)}')


if __name__ == '__main__':
    main()
