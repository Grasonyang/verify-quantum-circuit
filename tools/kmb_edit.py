"""串流改寫 .kmb：把一段指令解開成「一個指令一列」，插入或改掉指令後再寫回（issue #14）。

.kmb 是 struct of arrays（見 kmb_stream.py），一個指令的 qubit／bit 散在好幾個陣列裡，
直接在陣列上插入指令很麻煩。這裡把一段指令解開成 Ops：

    ops.types  (n,)    指令種類
    ops.q      (n, 3)  qubit 目標（沒用到的格子是 -1）
    ops.b      (n,)    寫入的 bit（沒有是 -1）
    ops.c      (n,)    條件 bit（沒有是 -1）

改完再用 encode() 變回 Chunk。整個檔案的改寫用 KmbWriter：一段一段 append，
每個資料陣列先寫到自己的暫存檔，最後接成一個 .kmb（記憶體只跟每段大小有關）。

用法：
    kmb = Kmb('in.kmb')
    w = KmbWriter('out.kmb', kmb)
    for chunk in kmb.chunks(4_000_000):
        ops = decode(chunk)
        ...                     # 改 ops
        w.append(encode(ops, chunk.start))
    w.close()
"""

from __future__ import annotations

import os
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kmb_stream import (HAS_1B, HAS_1Q, HAS_2Q, HAS_3Q, HAS_COND, HEADER_FMT, INFO_TAG, MAGIC,
                        QMASK, STREAMS, Chunk, Kmb, stream_counts)

# 常用的指令代碼
CX, CCX, CCZ, CZ, X, Z, HMR, R = 0x21, 0x31, 0x30, 0x20, 0x11, 0x10, 0x50, 0x12
CZ_IF, Z_IF, X_IF, CX_IF, CCX_IF, CCZ_IF = 0xA0, 0x90, 0x91, 0xA1, 0xB1, 0xB0
PUSH, POP = 0x81, 0x01
BIT_STORE0, BIT_STORE1, BIT_INVERT, BIT_INVERT_IF = 0x40, 0x41, 0x42, 0xC2


def nq_of(types: np.ndarray) -> np.ndarray:
    """每個指令有幾個 qubit 目標（0..3）。"""
    return (types & QMASK) >> 4


@dataclass
class Ops:
    types: np.ndarray
    q: np.ndarray
    b: np.ndarray
    c: np.ndarray

    def __len__(self) -> int:
        return len(self.types)

    def __getitem__(self, sl) -> 'Ops':
        return Ops(self.types[sl], self.q[sl], self.b[sl], self.c[sl])

    @staticmethod
    def empty() -> 'Ops':
        return Ops(np.zeros(0, np.uint8), np.zeros((0, 3), np.int64),
                   np.zeros(0, np.int64), np.zeros(0, np.int64))

    @staticmethod
    def concat(parts: list['Ops']) -> 'Ops':
        parts = [p for p in parts if len(p)]
        if not parts:
            return Ops.empty()
        return Ops(np.concatenate([p.types for p in parts]), np.concatenate([p.q for p in parts]),
                   np.concatenate([p.b for p in parts]), np.concatenate([p.c for p in parts]))


def op(kind: int, *qubits: int, b: int = -1, c: int = -1) -> Ops:
    """造一個指令，例如 op(CX, 3, 5)、op(CZ_IF, 3, 5, c=1234)。"""
    q = list(qubits) + [-1] * (3 - len(qubits))
    assert int(nq_of(np.array([kind], np.uint8))[0]) == len(qubits), (hex(kind), qubits)
    assert ((kind & HAS_1B) != 0) == (b >= 0) and ((kind & HAS_COND) != 0) == (c >= 0), hex(kind)
    return Ops(np.array([kind], np.uint8), np.array([q], np.int64),
               np.array([b], np.int64), np.array([c], np.int64))


def decode(chunk: Chunk) -> Ops:
    """Chunk（struct of arrays）→ 一個指令一列。"""
    t = chunk.types
    n = len(t)
    nq = nq_of(t)
    q = np.full((n, 3), -1, dtype=np.int64)
    for k, arrs in ((3, chunk.qqq), (2, chunk.qq), (1, (chunk.q,))):
        rows = np.flatnonzero(nq == k)
        for j in range(k):
            q[rows, j] = arrs[j]
    b = np.full(n, -1, dtype=np.int64)
    b[np.flatnonzero(t & HAS_1B)] = chunk.b
    c = np.full(n, -1, dtype=np.int64)
    c[np.flatnonzero(t & HAS_COND)] = chunk.cond
    return Ops(t.copy(), q, b, c)


def encode(ops: Ops, start: int = 0) -> Chunk:
    """一個指令一列 → Chunk。"""
    t = ops.types
    nq = nq_of(t)
    u = lambda a: np.ascontiguousarray(a, dtype=np.uint32)  # noqa: E731
    r3, r2, r1 = (np.flatnonzero(nq == k) for k in (3, 2, 1))
    return Chunk(start, t,
                 (u(ops.q[r3, 0]), u(ops.q[r3, 1]), u(ops.q[r3, 2])),
                 (u(ops.q[r2, 0]), u(ops.q[r2, 1])),
                 u(ops.q[r1, 0]),
                 u(ops.b[np.flatnonzero(t & HAS_1B)]),
                 u(ops.c[np.flatnonzero(t & HAS_COND)]))


def insert(ops: Ops, where: np.ndarray, new: list[Ops]) -> Ops:
    """在 ops 的第 where[k] 個指令之前插入 new[k]（where 要由小到大）。"""
    parts = []
    prev = 0
    for w, n in zip(where, new):
        parts.append(ops[prev:w])
        parts.append(n)
        prev = int(w)
    parts.append(ops[prev:])
    return Ops.concat(parts)


class KmbWriter:
    """一段一段寫出完整的 .kmb；暫存器沿用原檔，num_qubits／num_bits 依實際用到的最大編號。"""

    def __init__(self, path, like: Kmb, extra_qubits: int = 0, extra_bits: int = 0):
        self.path = Path(path)
        self.like = like
        self.tmp = Path(str(self.path) + '.parts')
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.files = {name: open(self.tmp / name, 'wb') for name in ('types', *STREAMS)}
        self.counts = dict.fromkeys(('types', *STREAMS), 0)
        self.max_q = like.header['num_qubits'] + extra_qubits - 1
        self.max_b = like.header['num_bits'] + extra_bits - 1

    def append(self, chunk: Chunk) -> None:
        t = chunk.types[chunk.types != INFO_TAG]
        assert len(t) == len(chunk.types), '不支援 INFO_TAG'
        self.files['types'].write(t.tobytes())
        self.counts['types'] += len(t)
        data = dict(zip(STREAMS, [*chunk.qqq, *chunk.qq, chunk.q, chunk.b, chunk.cond]))
        for name, arr in data.items():
            arr = np.asarray(arr, dtype='<u4')
            if len(arr):
                if name in ('b0', 'bc'):
                    self.max_b = max(self.max_b, int(arr.max()))
                else:
                    self.max_q = max(self.max_q, int(arr.max()))
            self.files[name].write(arr.tobytes())
            self.counts[name] += len(arr)

    def close(self) -> None:
        for f in self.files.values():
            f.close()
        c = self.counts
        header = MAGIC + struct.pack(
            HEADER_FMT, 2, self.max_q + 1, self.max_b + 1, len(self.like.register_packets),
            c['types'], c['qqq0'], c['qq0'], c['q0'], c['b0'], c['bc'], 0, 0, 0)
        with open(self.path, 'wb') as out:
            out.write(header)
            for p in self.like.register_packets:
                out.write(p)
            out.write(struct.pack('<QQ', 1, c['types']))
            with open(self.tmp / 'types', 'rb') as f:
                shutil.copyfileobj(f, out, 1 << 24)
            for k, name in enumerate(STREAMS):
                size = 4 * c[name] if name != 'angle' else 0
                out.write(struct.pack('<QQ', k + 2, size))
                if name != 'angle':
                    with open(self.tmp / name, 'rb') as f:
                        shutil.copyfileobj(f, out, 1 << 24)
            out.write(struct.pack('<QQQ', 11, 8, 0))   # 沒有 INFO_TAG
        for name in self.files:
            os.remove(self.tmp / name)
        self.tmp.rmdir()


def check_counts(chunk: Chunk) -> None:
    """encode 出來的 Chunk 各陣列長度要跟指令種類一致。"""
    c = stream_counts(chunk.types)
    got = dict(zip(STREAMS, [*chunk.qqq, *chunk.qq, chunk.q, chunk.b, chunk.cond]))
    for k in STREAMS:
        if k != 'angle':
            assert len(got[k]) == c[k], (k, len(got[k]), c[k])
