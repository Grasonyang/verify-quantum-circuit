"""dqi B 類失敗分析的共用函式（issue #69）。給 dqi_bfix_*.py 用，不單獨執行。

- 造輸入：照官方公式算症狀（S_i = sum_j e_j * alpha^((i+1) j)）。
- 讀 dqi_replay.py --dump-at 存下的狀態（state_dumps.npz），依 70 個症狀暫存器分組。
- GF(2) 線性代數：判斷某個 bit 是不是一組 bit 的仿射函數。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

import kickmix as km

DQI_DIR = Path.home() / '.datasets/google-vqcc/data/verifiers/dqi'
sys.path.insert(0, str(DQI_DIR))
import verify_submission_dqi as ver  # noqa: E402

SPEC = ver.ProblemSpecDQI.benchmark_instance()
TABLES = ver.FieldTables(km.GF2Field(SPEC.degree))
LOG, ALOG, ORD = TABLES.log, TABLES.antilog, TABLES.order
ROWS = np.arange(1, SPEC.n + 1, dtype=np.int64)[:, None]
NQ = 900


def gf_mul(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return np.where((a == 0) | (b == 0), 0, ALOG[(LOG[a] + LOG[b]) % ORD])


def syndromes_of(pos, vals) -> np.ndarray:
    pos = np.asarray(pos, dtype=np.int64); vals = np.asarray(vals, dtype=np.int64)
    if len(pos) == 0:
        return np.zeros(SPEC.n, dtype=np.int64)
    exps = (LOG[vals][None, :] + ROWS * pos[None, :]) % ORD
    return np.bitwise_xor.reduce(ALOG[exps], axis=1)


def weight_probs() -> np.ndarray:
    return ver.optimal_dqi_weights(SPEC.m, SPEC.max_errors, SPEC.degree, SPEC.r) ** 2


class Shots:
    """累積自訂輸入，存成 dqi_replay.py --shots-npz 的格式（多一欄 tags）。"""

    def __init__(self, rng):
        self.rng = rng
        self.rows = []

    def random_m(self):
        return self.rng.integers(0, 4095, size=SPEC.m, endpoint=True)

    def random_vals(self, n):
        return self.rng.integers(1, 4095, size=n, endpoint=True)

    def random_pos(self, w, avoid=()):
        if len(avoid) == 0:
            return np.sort(self.rng.choice(SPEC.m, size=w, replace=False))
        free = np.setdiff1d(np.arange(SPEC.m), np.asarray(avoid))
        return np.sort(self.rng.choice(free, size=w, replace=False))

    def add(self, tag, pos, vals, mrow=None):
        pos = np.asarray(pos, dtype=np.int64); vals = np.asarray(vals, dtype=np.int64)
        mrow = self.random_m() if mrow is None else mrow
        ph = sum(int(x).bit_count() for x in vals & mrow[pos]) & 1 == 1
        p = np.full(SPEC.max_errors, -1); v = np.full(SPEC.max_errors, -1)
        p[:len(pos)] = pos; v[:len(vals)] = vals
        self.rows.append((syndromes_of(pos, vals), mrow, ph, p, v, tag))

    def save(self, path, fill_weight=30):
        while len(self.rows) % 256:
            self.add('fill', self.random_pos(fill_weight), self.random_vals(fill_weight))
        cols = list(zip(*self.rows))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, syndromes=np.array(cols[0]), mbuc=np.array(cols[1]), phases=np.array(cols[2]),
                 err_pos=np.array(cols[3]), err_val=np.array(cols[4]), tags=np.array(cols[5]))
        print(f'{path}：{len(self.rows)} 發')


def register_map(registers_kmb) -> tuple[list[list[int]], list[int]]:
    """回傳 (REG, ANC)：REG[i] = S_i 的 12 個 qubit 編號（bit 0 在前），ANC = 其餘 qubit。"""
    registers = km.Circuit.from_file(str(registers_kmb))
    syn_q, _, _ = ver.validate_registers(registers, SPEC)
    idx = {km.q(k): k for k in range(NQ)}
    reg = [[idx[q] for q in syn_q[12 * i:12 * i + 12]] for i in range(SPEC.n)]
    used = {q for r in reg for q in r}
    return reg, [q for q in range(NQ) if q not in used]


class Dumps:
    """state_dumps.npz：鍵 'b<batch>_at<切點>' → packbits((qubit, shot))。"""

    def __init__(self, path):
        self.d = np.load(path)
        keys = [re.match(r'b(\d+)_at(\d+)', k) for k in self.d.files]
        self.batches = sorted({int(m[1]) for m in keys})
        self.cuts = sorted({int(m[2]) for m in keys})

    def bits(self, batch: int, cut: int) -> np.ndarray:
        """(qubit, shot) 的 0/1。"""
        return np.unpackbits(self.d[f'b{batch}_at{cut}'], axis=1)[:, :256]

    def all_shots(self, cut: int) -> np.ndarray:
        """(shot, qubit)，所有 batch 接起來。"""
        return np.concatenate([self.bits(b, cut) for b in self.batches], axis=1).T


def reg_values(bits_qs: np.ndarray, reg) -> np.ndarray:
    """bits_qs (qubit, shot) → (shot, 70) 的 12 位元值（照暫存器宣告的 bit 順序）。"""
    return np.stack([(bits_qs[r].astype(np.int64) << np.arange(12)[:, None]).sum(axis=0) for r in reg], axis=1)


def pack_cols(mat) -> list[int]:
    """(shot, feature) 的 0/1 → 每個 feature 一個 Python 整數（第 i 個 bit = 第 i 發）。"""
    mat = np.asarray(mat, dtype=np.uint8)
    return [int.from_bytes(np.packbits(mat[:, c], bitorder='little').tobytes(), 'little')
            for c in range(mat.shape[1])]


class Span:
    """GF(2) 向量（Python 整數）張成的空間；contains 回傳 (是否在內, 用到哪些向量的遮罩)。"""

    def __init__(self):
        self.basis = {}
        self.n = 0

    def _reduce(self, v, combo):
        while v:
            p = v.bit_length() - 1
            if p not in self.basis:
                return v, combo
            bv, bc = self.basis[p]
            v ^= bv; combo ^= bc
        return 0, combo

    def add(self, v) -> bool:
        r, combo = self._reduce(v, 1 << self.n)
        self.n += 1
        if r:
            self.basis[r.bit_length() - 1] = (r, combo)
        return bool(r)

    def contains(self, v):
        r, combo = self._reduce(v, 0)
        return r == 0, combo

    @property
    def rank(self) -> int:
        return len(self.basis)
