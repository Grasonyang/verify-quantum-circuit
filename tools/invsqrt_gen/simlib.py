"""invsqrt_gen 共用：讀電路文字、全部 x 的批次模擬。

電路一律用「kmx 文字的行」表示（一行一條指令），方便切段、接段。
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import kickmix as km
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# 基底電路：公開最佳 e7528f5d（60,112.00）。19ac00a3 在 DIV2 這兩段和它逐字相同，也可以當基底。
BASE = ROOT / 'out' / 'invsqrt_gen' / 'base-e7528f5d.kmb'
WIDTH = 22
MAX_X = 3 * (2**10 - 2) ** 2
NQ = 36


def load(path=BASE):
    """回傳 (宣告行, 指令行)。"""
    c = km.Circuit.from_file(str(path))
    t = io.StringIO()
    c.to_file(t, format='kmx')
    decl, ops = [], []
    for line in t.getvalue().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        (decl if line.startswith(('REGISTER', 'APPEND_TO_REGISTER')) else ops).append(line)
    return decl, ops


def circuit(decl, ops):
    return km.Circuit('\n'.join(list(decl) + list(ops)))


def start(xs, seed, counting=False):
    """x 寫進 q0..q21 的模擬器。"""
    sim = km.Simulator(batch_size=len(xs), counting_operations=counting, debug_print=False, seed=seed)
    v = np.asarray(xs, dtype=np.uint64)
    bits = (v[None, :] >> np.arange(WIDTH, dtype=np.uint64)[:, None]) & 1 == 1
    sim.write_across_shots(km.array([km.q(i) for i in range(WIDTH)]), bits)
    return sim


def read_all(sim, nq=NQ):
    """(qubit, shot) 的 bool 陣列。"""
    return np.asarray(sim.read_across_shots(km.array([km.q(i) for i in range(nq)])))


def pack(bits):
    """(qubit, shot) bool → 每個 shot 一個 uint64。"""
    w = np.uint64(1) << np.arange(bits.shape[0], dtype=np.uint64)
    return (bits.astype(np.uint64) * w[:, None]).sum(axis=0, dtype=np.uint64)


def sample_xs(n, seed=1):
    """邊界值 + log 均勻 + 均勻。"""
    rng = np.random.default_rng(seed)
    xs = [1, 2, 3, 4, 5, 63, 64, 255, 256, 484, MAX_X, MAX_X - 1]
    xs += [int(2 ** rng.uniform(0, np.log2(MAX_X))) for _ in range(n // 2)]
    xs += [int(v) for v in rng.integers(1, MAX_X + 1, n - len(xs))]
    return np.array(xs[:n], dtype=np.uint64)
