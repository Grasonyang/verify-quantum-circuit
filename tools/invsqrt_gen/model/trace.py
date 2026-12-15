"""在真電路上取「指定指令之前」的 36 條線狀態（每個 x 一個 uint64）。

  all_x(points)        全部 3,133,452 個 x，4 個行程，結果快取在 out/invsqrt_gen/model/trace/
  sample(points, xs)   一小批 x（解讀電路時用）
  every(a, b, xs)      a..b 每一條指令之前的狀態（條件區塊內的點回傳區塊開始時的狀態）

用法：uv run python tools/invsqrt_gen/model/trace.py 3940 5619 ...   # 取這些切點的全部 x 狀態
記憶體：每個行程一批 65,536 個 x，遠低於 1 GiB。
"""
from __future__ import annotations

import multiprocessing as mp
import sys
from pathlib import Path

import kickmix as km
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from simlib import BASE, MAX_X, NQ, ROOT, load, pack, read_all, start  # noqa: E402

OUT = ROOT / 'out' / 'invsqrt_gen' / 'model'
CACHE = OUT / 'trace'
G = {}


def depth0(ops):
    """每條指令之前的條件巢狀深度。"""
    d, out = 0, []
    for s in ops:
        out.append(d)
        if s.startswith('PUSH_CONDITION'):
            d += 1
        elif s.startswith('POP_CONDITION'):
            d -= 1
    return out + [d]


def run_points(ops, xs, points, seed=7):
    """回傳 (len(points), len(xs)) uint64。points 要遞增、且不在條件區塊裡。"""
    dep = depth0(ops)
    sim = start(xs, seed)
    out = np.zeros((len(points), len(xs)), dtype=np.uint64)
    prev = 0
    for i, p in enumerate(points):
        assert dep[p] == 0, f'切點 {p} 在條件區塊裡'
        if p > prev:
            sim.do(km.Circuit('\n'.join(ops[prev:p])))
        prev = p
        out[i] = pack(read_all(sim))
    return out


def sample(points, xs, seed=7, base=BASE):
    _, ops = load(base)
    return run_points(ops, np.asarray(xs, dtype=np.uint64), sorted(points), seed)


def every(a, b, xs, seed=7, base=BASE):
    """a..b（含 b）每個點的狀態；條件區塊內的點沿用區塊開始時的狀態。回傳 (b-a+1, len(xs)) uint64。"""
    _, ops = load(base)
    dep = depth0(ops)
    xs = np.asarray(xs, dtype=np.uint64)
    sim = start(xs, seed)
    if a:
        sim.do(km.Circuit('\n'.join(ops[:a])))
    out = np.zeros((b - a + 1, len(xs)), dtype=np.uint64)
    out[0] = pack(read_all(sim))
    buf = []
    for i in range(a, b):
        buf.append(ops[i])
        if dep[i + 1] == 0:
            sim.do(km.Circuit('\n'.join(buf)))
            buf = []
            out[i + 1 - a] = pack(read_all(sim))
        else:
            out[i + 1 - a] = out[i - a]
    return out


def _init(base):
    _, G['ops'] = load(base)


def _work(task):
    b0, n, points, seed = task
    xs = np.arange(b0, b0 + n, dtype=np.uint64)
    return b0, run_points(G['ops'], xs, points, seed + b0)


def all_x(points, seed=7, base=BASE, tag='base', workers=4, limit=MAX_X, batch=65536):
    """全部 x 在各切點的狀態：dict 切點 -> uint64 陣列（索引 = x − 1）。有快取。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    points = sorted(set(points))
    files = {p: CACHE / f'{tag}-s{seed}-{p}.npy' for p in points}
    todo = [p for p in points if not files[p].exists()] if limit == MAX_X else points
    if todo:
        tasks = [(b, min(batch, limit + 1 - b), todo, seed) for b in range(1, limit + 1, batch)]
        with mp.Pool(workers, initializer=_init, initargs=(base,)) as pool:
            res = sorted(pool.imap_unordered(_work, tasks), key=lambda r: r[0])
        arr = np.concatenate([r[1] for r in res], axis=1)
        if limit != MAX_X:
            return {p: arr[i] for i, p in enumerate(todo)}
        for i, p in enumerate(todo):
            np.save(files[p], arr[i])
    return {p: np.load(files[p]) for p in points}


def bit(state, q):
    return (state >> np.uint64(q)) & np.uint64(1)


def reg(state, qubits, invert=False):
    """把 qubits（低位到高位）讀成整數。"""
    v = np.zeros(state.shape, dtype=np.int64)
    for i, q in enumerate(qubits):
        b = bit(state, q).astype(np.int64)
        v |= (1 - b if invert else b) << i
    return v


def locate(state, value, nbits, lo=0):
    """value 的每個位元在哪條線上：回傳 [(位元, 線, 是否反相) 或 (位元, None, 相符比例最高的線)]。"""
    out = []
    n = len(value)
    cols = [bit(state, q).astype(bool) for q in range(NQ)]
    for i in range(lo, lo + nbits):
        t = ((value >> i) & 1).astype(bool)
        best = None
        for q in range(NQ):
            m = int((cols[q] == t).sum())
            for inv, mm in ((False, m), (True, n - m)):
                if best is None or mm > best[0]:
                    best = (mm, q, inv)
        out.append((i, best[1], best[2], best[0] / n))
    return out


if __name__ == '__main__':
    pts = [int(v) for v in sys.argv[1:]]
    d = all_x(pts)
    for p in pts:
        print(p, d[p].shape, hex(int(d[p][483])))
