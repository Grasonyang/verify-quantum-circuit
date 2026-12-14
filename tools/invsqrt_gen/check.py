"""對全部 3,133,452 個 x 模擬一份 invsqrt 電路，檢查並量測：

  1. x 有沒有還原、scratch 有沒有歸零
  2. 每個 rotation 作用時那個 qubit 的值（存成 npz，可和另一份電路比）
  3. 最後的總相位和官方目標差多少（不過的 x 數、最小餘裕、最大 誤差/容許）
  4. 每 shot 平均 Toffoli：整份，以及 --stage 指定的指令範圍

每個 x 只跑 1 個 shot（官方跑 64 個），量測結果的亂數用 --seed。
6 個行程平行，每個行程一批 65,536 個 x，記憶體遠低於 1 GiB。

用法：
  uv run python tools/invsqrt_gen/check.py 電路.kmb out/invsqrt_gen/名稱 [--stage 3940:5619 --stage 26834:29549] [--ref 另一份.npz]
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from fractions import Fraction
from pathlib import Path

import kickmix as km
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simlib import MAX_X, WIDTH, load, start  # noqa: E402

MASK64 = (1 << 64) - 1
G = {}


def is_rotation(line):
    return line.startswith('Z_POW') and Fraction(line.split()[2]) % Fraction(1, 4) != 0


def units(half_turns):
    n, d = Fraction(half_turns).as_integer_ratio()
    return (((n << 64) // d + 1) >> 1) & MASK64


def init(path, stages):
    decl, ops = load(path)
    rot = [i for i, s in enumerate(ops) if is_rotation(s)]
    assert all(' if ' not in ops[i] for i in rot)
    cuts = sorted(set([0, len(ops)] + rot + [v for st in stages for v in st]))
    G.update(ops=ops, rot=rot, cuts=cuts, stages=stages, nq=km.Circuit.from_file(str(path)).num_qubits,
             pieces=[km.Circuit('\n'.join(ops[a:b])) for a, b in zip(cuts[:-1], cuts[1:])])


def work(task):
    b0, n, seed = task
    xs = np.arange(b0, b0 + n, dtype=np.uint64)
    sim = start(xs, seed + b0, counting=True)
    rot, cuts = G['rot'], G['cuts']
    rotset = {r: j for j, r in enumerate(rot)}
    bits = np.zeros((len(rot), n), dtype=bool)
    tof = []
    for (a, b), piece in zip(zip(cuts[:-1], cuts[1:]), G['pieces']):
        if a in rotset:
            q = int(G['ops'][a].split()[1][1:])
            bits[rotset[a]] = np.asarray(sim.read_across_shots(km.array([km.q(q)])))[0]
        sim.do(piece)
        tof.append(sim.operation_statistics().num_toffoli_like)
    allq = np.asarray(sim.read_across_shots(km.array([km.q(i) for i in range(G['nq'])])))
    xout = (allq[:WIDTH].astype(np.uint64) << np.arange(WIDTH, dtype=np.uint64)[:, None]).sum(axis=0)
    bad_x = int((xout != xs).sum())
    bad_s = int(allq[WIDTH:].any(axis=0).sum())
    theta = np.array([units(sim.read_shot_phase(i)) for i in range(n)], dtype=np.uint64)
    st = sim.operation_statistics()
    return b0, bits, theta, bad_x, bad_s, tof, (st.num_toffoli_like, st.num_t_like)


def reference(xs):
    rs = [math.isqrt((1 << 130) // x) for x in xs.tolist()]
    target = np.array([((r + 1) >> 1) & MASK64 for r in rs], dtype=np.uint64)
    tol = np.array([min(r >> 25, 1 << 63) for r in rs], dtype=np.uint64)
    return target, tol


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('circuit')
    ap.add_argument('out', help='輸出檔名前綴（.json 與 .npz）')
    ap.add_argument('--stage', action='append', default=[], help='a:b，要另外算 Toffoli 的指令範圍')
    ap.add_argument('--ref', help='另一份 check 的 .npz，比 rotation 位元')
    ap.add_argument('--seed', type=int, default=20261215)
    ap.add_argument('--batch', type=int, default=65536)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--limit', type=int, default=MAX_X, help='只跑 x = 1..limit（除錯用）')
    args = ap.parse_args()
    stages = [tuple(int(v) for v in s.split(':')) for s in args.stage]
    t0 = time.time()
    init(args.circuit, stages)
    tasks = [(b, min(args.batch, args.limit + 1 - b), args.seed) for b in range(1, args.limit + 1, args.batch)]
    with mp.Pool(args.workers, initializer=init, initargs=(args.circuit, stages)) as pool:
        res = sorted(pool.imap_unordered(work, tasks), key=lambda r: r[0])
    n = args.limit
    bits = np.concatenate([r[1] for r in res], axis=1)
    theta = np.concatenate([r[2] for r in res])
    cuts = G['cuts']
    tof = np.sum([r[5] for r in res], axis=0) / n
    seg = np.diff(np.concatenate([[0], tof]))
    stage_tof = {f'{a}:{b}': float(sum(seg[i] for i, c in enumerate(cuts[:-1]) if a <= c < b)) for a, b in stages}
    xs = np.arange(1, n + 1, dtype=np.uint64)
    target, tol = reference(xs)
    err = (theta - target).view(np.int64)
    used = np.abs(err).astype(np.float64)
    tolf = tol.astype(np.float64)
    margin = tolf - used
    ratio = used / tolf
    n_rot = len(G['rot'])
    toffoli = sum(r[6][0] for r in res) / n
    t_like = sum(r[6][1] for r in res) / n
    out = {
        'circuit': args.circuit, 'x_checked': n, 'seconds': round(time.time() - t0, 1),
        'x_not_restored': sum(r[3] for r in res), 'scratch_dirty': sum(r[4] for r in res),
        'phase_fail_x': int((margin < 0).sum()), 'max_err_over_tol': float(ratio.max()),
        'worst_x': int(np.argmax(ratio)) + 1, 'min_margin_turn': float(margin.min() / 2**64),
        'toffoli_per_shot': toffoli, 't_per_shot': t_like, 'n_rot': n_rot, 'stage_toffoli': stage_tof,
    }
    if margin.min() > 0:
        eps = math.pi * margin.min() / 2**64 / n_rot
        t_rot = 0.56 * math.log2(1 / eps) + 5.3
        c = toffoli + (t_like + n_rot * t_rot) / 4
        out.update(t_per_rotation=t_rot, c_per_shot=c, cost=36 * c)
    if args.ref:
        ref = np.load(args.ref)
        rb = np.unpackbits(ref['bits'], axis=1, count=int(ref['n']))[:, :n].astype(bool)
        out['rot_bits_differ_x'] = int((rb != bits).any(axis=0).sum()) if rb.shape == bits.shape else -1
        out['phase_differ_x'] = int((ref['theta'][:n] != theta).sum())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out + '.npz', bits=np.packbits(bits, axis=1), theta=theta, n=n)
    Path(args.out + '.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
