"""定位 dqi 失敗 shot 從哪個指令開始出錯（issue #14）。記憶體 ≤ 4 GiB。

dqi_replay.py 只在切點讀 qubit；但 HMR 會把 qubit 歸零，失敗 shot 的「不該有的值」常常在兩個切點之間
被 HMR 量掉，切點上看不到。這個工具直接跑一段電路，在裡面插探針：

1. hmr：在 [A, B) 每個 HMR 之前，把要量的 qubit 用 CX 複製到一個新的探針 qubit（編號 900 起），
   最後讀探針。列出「參考 shot 全是 0、失敗 shot 不是 0」的 HMR：這些 HMR 把資訊丟掉了。
2. span：在指定時間點讀全部 900 個 qubit，算參考 shot 的狀態滿足的所有 GF(2) 線性關係（含常數），
   看失敗 shot 有沒有違反。電路對同一個時間點的所有 shot 做的是同一件事，所以參考 shot 都滿足的關係
   大多是電路結構上的恆等式；失敗 shot 第一次違反的時間點就是出錯的位置（用二分法縮小）。
3. rare：每 step 個指令讀一次全部 qubit，列出「參考 shot 幾乎都是 0（例外 ≤ k 發）、失敗 shot 是 1」的 qubit。

輸入用 dqi_make_shots.py 造的 npz：前 --nfail 發是要查的失敗輸入，其餘是參考 shot（同 weight 較好）。
span 需要的參考 shot 要比狀態的自由度多（約 900），建議 4096 發（--batches 16）。

用法（先 free -g；ulimit -v 4194304）：
    python tools/dqi_probe.py hmr  <dqi.kmb> <shots.npz> --nfail 4 --from 82250000 --to 132046295
    python tools/dqi_probe.py span <dqi.kmb> <shots.npz> --nfail 4 --batches 16 --at 92000000,92030000
    python tools/dqi_probe.py rare <dqi.kmb> <shots.npz> --nfail 4 --batches 16 --from 92000000 --to 92030000 --step 50
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

import kickmix as km

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kmb_edit import CX, Ops, decode, encode, insert, op  # noqa: E402
from kmb_stream import POP, PUSH, Kmb  # noqa: E402

DQI_DIR = Path.home() / '.datasets/google-vqcc/data/verifiers/dqi'
sys.path.insert(0, str(DQI_DIR))
import verify_submission_dqi as ver  # noqa: E402

NQ = 900


class Runner:
    """一組模擬器（每批 256 發），可以從頭跑到某個位置，再一段一段往下跑（可以先改指令）。"""

    def __init__(self, kmb: Kmb, shots_npz: Path, batches: int, work: Path):
        self.kmb = kmb
        self.work = work
        work.mkdir(parents=True, exist_ok=True)
        regs = work / 'registers.kmb'
        if not regs.exists():   # 先寫暫存檔再改名，避免別的程序讀到寫一半的檔
            tmp = work / f'registers.{os.getpid()}.tmp'
            kmb.write_registers_only(tmp)
            tmp.rename(regs)
        registers = km.Circuit.from_file(str(regs))
        spec = ver.ProblemSpecDQI.benchmark_instance()
        syn_q, mbuc_b, _ = ver.validate_registers(registers, spec)
        d = np.load(shots_npz)
        self.sims = []
        for b in range(batches):
            sl = slice(256 * b, 256 * (b + 1))
            sim = km.Simulator(batch_size=256, debug_print=False, counting_operations=False, seed=1 + b)
            sim.use_same_registers_as(registers)
            sim.write_across_shots(km.array(syn_q), ver.to_bits(d['syndromes'][sl], 12))
            sim.write_across_shots(km.array(mbuc_b), ver.to_bits(d['mbuc'][sl], 12))
            self.sims.append(sim)
        self.pos = 0

    def valid(self, t: int) -> int:
        """t 之前（含）最近一個不在 PUSH_CONDITION 區塊內的切點。"""
        return max(c for c in self.kmb.cut_points([t]) if c <= t)

    def run_ops(self, ops: Ops) -> None:
        path = self.work / f'piece_{os.getpid()}.kmb'   # 每個程序自己的檔，兩個探針同時跑也不會互相蓋掉
        self.kmb.write_segment(path, encode(ops), registers=False)
        c = km.Circuit.from_file(str(path), format='kmb')
        for s in self.sims:
            s.do(c)

    def ops(self, a: int, b: int) -> Ops:
        return decode(next(self.kmb.chunks(b - a, start=a, stop=b)))

    def advance(self, t: int, piece: int = 4_000_000) -> None:
        """不改指令，從目前位置跑到 t（t 要是合法切點）。"""
        while self.pos < t:
            e = self.valid(min(self.pos + piece, t)) if self.pos + piece < t else t
            if e <= self.pos:
                e = t
            self.run_ops(self.ops(self.pos, e))
            self.pos = e

    def read(self, qubits) -> np.ndarray:
        arr = km.array([km.q(int(x)) for x in qubits])
        return np.concatenate([s.read_across_shots(arr) for s in self.sims], axis=1)


def affine_span_check(ref: np.ndarray, fail: np.ndarray):
    """ref (qubit, shot) 的列空間（每發一列，加常數 1）；回傳 rank 與每發失敗 shot 是否在空間外。"""
    M = np.concatenate([ref.T, np.ones((ref.shape[1], 1), np.uint8)], axis=1).astype(np.uint8)
    row, piv = 0, []
    for c in range(M.shape[1]):
        r = np.flatnonzero(M[row:, c]) + row
        if len(r) == 0:
            continue
        M[[row, r[0]]] = M[[r[0], row]]
        others = np.flatnonzero(M[:, c])
        others = others[others != row]
        M[others] ^= M[row]
        piv.append(c)
        row += 1
    out = []
    for s in range(fail.shape[1]):
        v = np.concatenate([fail[:, s], [1]]).astype(np.uint8)
        for i, c in enumerate(piv):
            if v[c]:
                v ^= M[i]
        out.append(bool(v.any()))
    return row, out


def cmd_hmr(args, run: Runner) -> None:
    A = run.valid(args.from_)
    B = run.valid(args.to) if args.to < run.kmb.num_ops else run.kmb.num_ops
    run.advance(A)
    # 分段跑，每段在 HMR 前插 CX(q, 探針)
    bounds = sorted({A, B, *[run.valid(x) for x in range(A + 4_000_000, B, 4_000_000)]})
    pos_all, q_all = [], []
    probe = NQ
    for a, b in zip(bounds[:-1], bounds[1:]):
        ops = run.ops(a, b)
        hm = np.flatnonzero((ops.types == 0x50) | (ops.types == 0xD0))
        new = [op(CX, int(ops.q[i, 0]), probe + k) for k, i in enumerate(hm)]
        run.run_ops(insert(ops, hm, new))
        pos_all.append(hm + a)
        q_all.append(ops.q[hm, 0])
        probe += len(hm)
    pos = np.concatenate(pos_all)
    val = run.read(NQ + np.arange(len(pos)))
    fail, ref = val[:, :args.nfail], val[:, args.nfail:]
    zero_ref = ~ref.any(axis=1)
    bad = zero_ref[:, None] & fail
    print(f'HMR {len(pos)} 個，參考 shot 全為 0 的 {int(zero_ref.sum())} 個')
    for s in range(args.nfail):
        rows = np.flatnonzero(bad[:, s])
        first = int(pos[rows[0]]) if len(rows) else None
        print(f'失敗 shot {s}：第一個丟掉資訊的 HMR 在 {first}，共 {len(rows)} 個')
    if args.out:
        np.savez_compressed(args.out, pos=pos, qubit=np.concatenate(q_all), val=np.packbits(val, axis=1))


def cmd_span(args, run: Runner) -> None:
    times = sorted({run.valid(int(x)) for x in args.at.split(',')})
    for t in times:
        run.advance(t)
        st = run.read(range(NQ)).astype(np.uint8)
        rank, out = affine_span_check(st[:, args.nfail:], st[:, :args.nfail])
        print(f'{t}  參考 rank {rank}/901  失敗 shot 在空間外：{out}', flush=True)


def cmd_rare(args, run: Runner) -> None:
    A, B = run.valid(args.from_), run.valid(args.to)
    run.advance(A)
    ops = run.ops(A, B)
    depth = np.cumsum((ops.types == PUSH).astype(int) - (ops.types == POP))
    seen = set()
    p = 0
    while p < len(ops):
        e = min(p + args.step, len(ops))
        while e < len(ops) and depth[e - 1] != 0:
            e += 1
        run.run_ops(ops[p:e])
        st = run.read(range(NQ))
        ref, f = st[:, args.nfail:], st[:, :args.nfail]
        ones = ref.sum(axis=1)
        hits = [int(q) for q in np.flatnonzero((ones <= args.k) & f.any(axis=1)) if int(q) not in seen]
        if hits:
            print(A + p, A + e, [(q, int(ones[q])) for q in hits[:10]], flush=True)
            seen.update(hits)
        p = e


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('cmd', choices=('hmr', 'span', 'rare'))
    parser.add_argument('kmb', type=Path)
    parser.add_argument('shots', type=Path)
    parser.add_argument('--nfail', type=int, required=True, help='前幾發是失敗輸入')
    parser.add_argument('--batches', type=int, default=1, help='用幾批（每批 256 發）')
    parser.add_argument('--from', dest='from_', type=int, default=82_250_000)
    parser.add_argument('--to', type=int, default=132_046_295)
    parser.add_argument('--at', default='', help='span：要檢查的時間點（逗號分隔）')
    parser.add_argument('--step', type=int, default=1000, help='rare：每幾個指令讀一次')
    parser.add_argument('--k', type=int, default=0, help='rare：參考 shot 允許幾發例外')
    parser.add_argument('--out', type=Path, help='hmr：存探針值的 npz')
    parser.add_argument('--work', type=Path, default=Path('out/dqi_probe'))
    args = parser.parse_args()
    t0 = time.time()
    run = Runner(Kmb(args.kmb), args.shots, args.batches, args.work)
    {'hmr': cmd_hmr, 'span': cmd_span, 'rare': cmd_rare}[args.cmd](args, run)
    print(f'{time.time() - t0:.0f}s', file=sys.stderr)


if __name__ == '__main__':
    main()
