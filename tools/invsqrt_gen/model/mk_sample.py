"""解讀電路用的取樣軌跡：一批 x 在 0..END 每條指令之前的狀態，存成 npz。

用法：uv run python tools/invsqrt_gen/model/mk_sample.py [END=11700] [N=3000]
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trace as T  # noqa: E402


def xs_sample(n, seed=1):
    rng = np.random.default_rng(seed)
    small = np.arange(1, 600)
    logu = np.unique((2 ** rng.uniform(0, np.log2(T.MAX_X), n // 3)).astype(np.int64))
    uni = rng.integers(1, T.MAX_X + 1, n - len(small) - len(logu))
    return np.unique(np.concatenate([small, logu, uni, [T.MAX_X, T.MAX_X - 1, 484]])).astype(np.uint64)


if __name__ == '__main__':
    end = int(sys.argv[1]) if len(sys.argv) > 1 else 11700
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    xs = xs_sample(n)
    t0 = time.time()
    st = T.every(0, end, xs)
    T.OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(T.OUT / f'sample-0-{end}.npz', xs=xs, st=st)
    print(len(xs), st.shape, round(time.time() - t0, 1), 's')
