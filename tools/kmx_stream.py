"""串流讀 kickmix 的 .kmx 文字電路（例如上游 generator 釋出的 .kmx.xz 階段），轉成 kmb_edit.Ops（issue #14）。

每行一個指令，例如：
    CX q749 q50
    Z q50 if b55188
    HMR q50 b51487 if b51487
    PUSH_CONDITION if b49811

只支援 dqi 用到的指令（沒有 Z_POW）。REGISTER／APPEND_TO_REGISTER 行由 read_registers() 處理。
"""

from __future__ import annotations

import lzma
from pathlib import Path

import numpy as np

from kmb_edit import Ops

# 助記碼 → 沒有條件時的指令代碼（有 "if" 時再加 0x80）
BASE = {
    'NEG': 0x00, 'POP_CONDITION': 0x01, 'PUSH_CONDITION': 0x01,
    'Z': 0x10, 'X': 0x11, 'R': 0x12, 'HMR': 0x50,
    'CZ': 0x20, 'CX': 0x21, 'SWAP': 0x22,
    'CCZ': 0x30, 'CCX': 0x31, 'CSWAP': 0x32,
    'BIT_STORE0': 0x40, 'BIT_STORE1': 0x41, 'BIT_INVERT': 0x42,
}


def open_text(path):
    path = Path(path)
    return lzma.open(path, 'rt') if path.suffix == '.xz' else open(path)


def parse_lines(lines: list[str]) -> Ops:
    """把一批 KMX 行（不含暫存器行）轉成 Ops。"""
    n = len(lines)
    types = np.zeros(n, np.uint8)
    q = np.full((n, 3), -1, np.int64)
    b = np.full(n, -1, np.int64)
    c = np.full(n, -1, np.int64)
    for i, line in enumerate(lines):
        p = line.split()
        name = p[0]
        if len(p) >= 3 and p[-2] == 'if':
            c[i] = int(p[-1][1:])
            p = p[:-2]
            t = BASE[name] | 0x80
        else:
            t = BASE[name]
        types[i] = t
        k = 0
        for a in p[1:]:
            if a[0] == 'q':
                q[i, k] = int(a[1:])
                k += 1
            elif a[0] == 'b':
                b[i] = int(a[1:])
            else:
                raise ValueError(line)
    return Ops(types, q, b, c)


def read_ops(path, batch: int = 2_000_000):
    """依序產生 Ops（每批最多 batch 行），略過暫存器行與空行。"""
    buf = []
    with open_text(path) as f:
        for line in f:
            if not line.strip() or line.startswith(('REGISTER', 'APPEND_TO_REGISTER', '#')):
                continue
            buf.append(line)
            if len(buf) >= batch:
                yield parse_lines(buf)
                buf = []
    if buf:
        yield parse_lines(buf)


def read_registers(path) -> dict[str, list[str]]:
    """暫存器名稱 → 依序的成員（'q12' 或 'b34'）。"""
    names, members = {}, {}
    with open_text(path) as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            if p[0] == 'REGISTER':
                names[p[1]] = p[2].strip('"')
            elif p[0] == 'APPEND_TO_REGISTER':
                members.setdefault(p[2], []).append(p[1])
    return {names[r]: members.get(r, []) for r in names}
