"""造 dqi 的自訂輸入（給 dqi_replay.py --shots-npz 用）（issue #14）。

每發照官方的公式算症狀：S_i = sum_j e_j * alpha^((i+1) j)，phase = popcount(e & M) 的奇偶。
可以指定 error weight，或直接給錯誤的位置與值。

用法：
    # weight 1..17 每種 15 發，補滿成 256 的倍數（多的補 weight 30）
    python tools/dqi_make_shots.py out/shots/low.npz --weights 1-17 --per-weight 15 --fill 30
    # 照官方分佈抽 2560 發
    python tools/dqi_make_shots.py out/shots/rand.npz --official 2560 --seed 7
    # 從 JSON 讀指定的錯誤：[{"positions": [...], "values": [...]}, ...]
    python tools/dqi_make_shots.py out/shots/b.npz --errors-json fails.json --fill 30

輸出的 npz：syndromes (N,70)、mbuc (N,4095)、phases (N)、err_pos／err_val (N,35，不足補 -1)。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import kickmix as km

DQI_DIR = Path.home() / '.datasets/google-vqcc/data/verifiers/dqi'
sys.path.insert(0, str(DQI_DIR))
import verify_submission_dqi as ver  # noqa: E402

BATCH = ver.DEFAULT_BATCH_SIZE


def syndromes_of(tables, n: int, pos: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """一發的 70 個症狀（跟官方 sample_shots 同一個公式）。"""
    if len(pos) == 0:
        return np.zeros(n, dtype=np.int64)
    rows = np.arange(1, n + 1, dtype=np.int64)[:, None]
    exps = (tables.log[vals][None, :] + rows * pos[None, :]) % tables.order
    return np.bitwise_xor.reduce(tables.antilog[exps], axis=1)


def parse_range(text: str) -> list[int]:
    out = []
    for part in text.split(','):
        if '-' in part:
            a, b = part.split('-')
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def build(errors: list, spec, tables, rng) -> dict:
    """errors：每發一個 (位置陣列, 值陣列)。回傳 npz 要存的欄位。"""
    n_shots = len(errors)
    l = spec.max_errors
    max_value = (1 << spec.degree) - 1
    syn = np.zeros((n_shots, spec.n), dtype=np.int64)
    mbuc = rng.integers(0, max_value, size=(n_shots, spec.m), endpoint=True, dtype=np.int64)
    phases = np.zeros(n_shots, dtype=bool)
    err_pos = np.full((n_shots, l), -1, dtype=np.int64)
    err_val = np.full((n_shots, l), -1, dtype=np.int64)
    for s, (pos, vals) in enumerate(errors):
        pos = np.asarray(pos, dtype=np.int64)
        vals = np.asarray(vals, dtype=np.int64)
        syn[s] = syndromes_of(tables, spec.n, pos, vals)
        phases[s] = sum(int(x).bit_count() for x in vals & mbuc[s, pos]) & 1 == 1
        err_pos[s, :len(pos)] = pos
        err_val[s, :len(pos)] = vals
    return {'syndromes': syn, 'mbuc': mbuc, 'phases': phases,
            'err_pos': err_pos, 'err_val': err_val}


def random_error(spec, rng, k: int):
    max_value = (1 << spec.degree) - 1
    pos = rng.choice(spec.m, size=k, replace=False)
    vals = rng.integers(1, max_value, size=k, endpoint=True, dtype=np.int64)
    return pos, vals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--weights', default='', help='要造的 weight，例如 1-17 或 3,17')
    parser.add_argument('--per-weight', type=int, default=1, help='每種 weight 幾發')
    parser.add_argument('--official', type=int, default=0, help='照官方 weight 分佈另外抽幾發')
    parser.add_argument('--errors-json', type=Path, help='指定錯誤（positions、values）的 JSON')
    parser.add_argument('--fill', type=int, default=30,
                        help='補滿成 256 的倍數時用的 weight（-1 表示照官方分佈）')
    parser.add_argument('--total', type=int, default=0, help='至少補到這麼多發')
    args = parser.parse_args()

    spec = ver.ProblemSpecDQI.benchmark_instance()
    tables = ver.FieldTables(km.GF2Field(spec.degree))
    probs = ver.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    rng = np.random.default_rng(args.seed)

    errors = []
    if args.errors_json:
        for e in json.loads(args.errors_json.read_text()):
            errors.append((np.array(e['positions']), np.array(e['values'])))
    for k in parse_range(args.weights):
        for _ in range(args.per_weight):
            errors.append(random_error(spec, rng, k))
    for _ in range(args.official):
        errors.append(random_error(spec, rng, int(rng.choice(len(probs), p=probs))))
    while len(errors) % BATCH or len(errors) < max(args.total, 1):
        k = args.fill if args.fill >= 0 else int(rng.choice(len(probs), p=probs))
        errors.append(random_error(spec, rng, k))

    data = build(errors, spec, tables, rng)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **data)
    w = (data['err_pos'] >= 0).sum(axis=1)
    print(f'{args.out}：{len(errors)} 發，weight 分佈 {np.bincount(w).tolist()}')


if __name__ == '__main__':
    main()
