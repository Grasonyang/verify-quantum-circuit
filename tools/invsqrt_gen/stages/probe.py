"""對全部 x 模擬一份 invsqrt 電路，把指定指令位置的整體狀態存成 npz（每個 x 一個 uint64）。

  states[p] = 執行完 ops[:p] 之後 36 條線的值（bit q = 線 q）

量測結果用固定亂數；狀態只看 qubit 的值（相位不看）。4 個行程、每批 2^17 個 x，記憶體很小。

用法：
  uv run python tools/invsqrt_gen/stages/probe.py 電路.kmb out/invsqrt_gen/stages/st-base.npz 2073,3940,5619
"""
from __future__ import annotations

import multiprocessing as mp
import sys
from pathlib import Path

import kickmix as km
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simlib import MAX_X, NQ, load, pack, read_all, start  # noqa: E402

G = {}


def _init(path, points):
    _, ops = load(path)
    pts = sorted(points)
    G['pts'] = pts
    G['pieces'] = [km.Circuit('\n'.join(ops[a:b])) for a, b in zip([0] + pts[:-1], pts)]


def _work(task):
    b0, n = task
    xs = np.arange(b0, b0 + n, dtype=np.uint64)
    sim = start(xs, 777 + b0)
    out = []
    for piece in G['pieces']:
        sim.do(piece)
        out.append(pack(read_all(sim)))
    return b0, out


def dump(path, points, limit=MAX_X, batch=1 << 17, workers=4):
    """回傳 {p: uint64 陣列（索引 = x - 1）}。"""
    tasks = [(b, min(batch, limit + 1 - b)) for b in range(1, limit + 1, batch)]
    with mp.Pool(workers, initializer=_init, initargs=(str(path), list(points))) as pool:
        res = sorted(pool.imap_unordered(_work, tasks), key=lambda r: r[0])
    pts = sorted(points)
    return {p: np.concatenate([r[1][i] for r in res]) for i, p in enumerate(pts)}


def model(limit=MAX_X):
    """x 的基本量：k、m = x·4^k、s = isqrt(m)。"""
    xs = np.arange(1, limit + 1, dtype=np.int64)
    bl = np.floor(np.log2(xs.astype(np.float64))).astype(np.int64)
    bl = bl + ((xs >> (bl + 1)) > 0) - ((xs >> bl) == 0)
    k = (21 - bl) // 2
    m = xs << (2 * k)
    s = np.floor(np.sqrt(m.astype(np.float64))).astype(np.int64)
    s = s - (s * s > m)
    s = s + ((s + 1) * (s + 1) <= m)
    return xs, k, m, s


def bit(v, i):
    return ((v >> np.uint64(i)) & np.uint64(1)).astype(np.int64)


def roles(state, named, sel=None):
    """named = {名稱: 0/1 陣列}；回傳 {名稱: [線…]}（'~' 表示反相）。"""
    out = {}
    for name, ref in named.items():
        hit = []
        for q in range(NQ):
            b = bit(state, q)
            if sel is not None:
                b, r = b[sel], ref[sel]
            else:
                r = ref
            if (b == r).all():
                hit.append(f'q{q}')
            elif (b == 1 - r).all():
                hit.append(f'~q{q}')
        out[name] = hit
    return out


if __name__ == '__main__':
    path, out, pts = sys.argv[1], sys.argv[2], [int(v) for v in sys.argv[3].split(',')]
    st = dump(path, pts)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **{f'p{p}': v for p, v in st.items()})
    print('存了', sorted(st), '->', out)
