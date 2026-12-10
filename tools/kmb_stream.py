"""串流讀取 kickmix 的 .kmb 二進位電路檔（issue #22）。

1 GB 的 dqi.kmb 用 `km.Circuit.from_file` 整個載入要約 9 GB，GB10 上不行。
.kmb 的格式是「struct of arrays」：指令種類一個陣列、每種目標各一個陣列，
所以可以用 numpy 依檔案位移一段一段讀，記憶體只跟每段大小有關。

格式說明：https://github.com/quantumlib/Qualtran/blob/main/docs/kickmix/kickmix_binary_format.md

主要用法：
    kmb = Kmb('dqi.kmb')
    for chunk in kmb.chunks(4_000_000):
        chunk.types      # 這段每個指令的種類（uint8）
        chunk.qqq[0]     # 這段 3-qubit 指令的第 1 個 qubit（依出現順序）
        ...
    kmb.write_segment(path, start, stop)   # 把 [start, stop) 這段指令存成獨立的 .kmb
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC = bytes.fromhex('d750c7d5c329d326e3cc9f6834f2b8bf')

# 指令種類的位元（見格式說明的 OperationType）
HAS_1Q = 0x10
HAS_2Q = 0x20
HAS_3Q = 0x30
QMASK = 0x30
HAS_1B = 0x40
HAS_COND = 0x80

# 常用的指令種類代碼
OP_NAMES = {
    0x00: 'NEG', 0x80: 'NEG_IF', 0x01: 'POP_CONDITION', 0x81: 'PUSH_CONDITION',
    0x10: 'Z', 0x90: 'Z_IF', 0x11: 'X', 0x91: 'X_IF', 0x12: 'R', 0x92: 'R_IF',
    0x13: 'Z_POW', 0x93: 'Z_POW_IF', 0x50: 'HMR', 0xD0: 'HMR_IF',
    0x20: 'CZ', 0xA0: 'CZ_IF', 0x21: 'CX', 0xA1: 'CX_IF', 0x22: 'SWAP', 0xA2: 'SWAP_IF',
    0x30: 'CCZ', 0xB0: 'CCZ_IF', 0x31: 'CCX', 0xB1: 'CCX_IF', 0x32: 'CSWAP', 0xB2: 'CSWAP_IF',
    0x40: 'BIT_STORE0', 0xC0: 'BIT_STORE0_IF', 0x41: 'BIT_STORE1', 0xC1: 'BIT_STORE1_IF',
    0x42: 'BIT_INVERT', 0xC2: 'BIT_INVERT_IF', 0x06: 'INFO_TAG',
    0x07: 'DEBUG_PRINT_EMPTY', 0x87: 'DEBUG_PRINT_EMPTY_IF', 0x47: 'DEBUG_PRINT_C',
    0xC7: 'DEBUG_PRINT_C_IF', 0x17: 'DEBUG_PRINT_Q', 0x97: 'DEBUG_PRINT_Q_IF',
}
PUSH = 0x81
POP = 0x01
INFO_TAG = 0x06
HMR_OPS = (0x50, 0xD0)
R_OPS = (0x12, 0x92)

HEADER_FIELDS = ('version', 'num_qubits', 'num_bits', 'num_registers', 'num_ops',
                 'num_3q', 'num_2q', 'num_1q', 'num_1b', 'num_cond', 'num_angle',
                 'num_info_tags', 'num_info_tag_chars')
HEADER_FMT = '<4I9Q'
HEADER_SIZE = 16 + struct.calcsize(HEADER_FMT)

# 指令種類之後的資料陣列，依檔案中的順序（packet 2..10）
STREAMS = ('qqq0', 'qqq1', 'qqq2', 'qq0', 'qq1', 'q0', 'b0', 'bc', 'angle')


def stream_counts(types: np.ndarray) -> dict[str, int]:
    """一段指令會用掉每個資料陣列幾格。"""
    qbits = types & QMASK
    n3 = int(np.count_nonzero(qbits == HAS_3Q))
    n2 = int(np.count_nonzero(qbits == HAS_2Q))
    n1 = int(np.count_nonzero(qbits == HAS_1Q))
    nb = int(np.count_nonzero(types & HAS_1B))
    nc = int(np.count_nonzero(types & HAS_COND))
    na = int(np.count_nonzero((types == 0x13) | (types == 0x93)))
    return {'qqq0': n3, 'qqq1': n3, 'qqq2': n3, 'qq0': n2, 'qq1': n2,
            'q0': n1, 'b0': nb, 'bc': nc, 'angle': na}


@dataclass
class Chunk:
    """一段連續的指令。陣列裡的 qubit／bit 編號都是 uint32。"""
    start: int                  # 第一個指令在整個電路的位置
    types: np.ndarray           # 每個指令的種類
    qqq: tuple                  # 3-qubit 指令的三個目標
    qq: tuple                   # 2-qubit 指令的兩個目標
    q: np.ndarray               # 1-qubit 指令的目標
    b: np.ndarray               # 寫入的 bit（HMR、BIT_*）
    cond: np.ndarray            # 條件 bit（*_IF、PUSH_CONDITION）

    def positions(self, mask: np.ndarray) -> np.ndarray:
        """mask 為真的指令在整個電路的位置。"""
        return np.flatnonzero(mask) + self.start


class Kmb:
    """一個 .kmb 檔：讀表頭、暫存器、各陣列在檔案中的位置，不讀指令本身。"""

    def __init__(self, path):
        self.path = Path(path)
        with open(self.path, 'rb') as f:
            head = f.read(HEADER_SIZE)
            if head[:16] != MAGIC:
                raise ValueError(f'{path} 不是 kmb 檔')
            self.header = dict(zip(HEADER_FIELDS, struct.unpack(HEADER_FMT, head[16:])))
            if self.header['version'] != 2:
                raise ValueError(f"只支援第 2 版，這個檔是第 {self.header['version']} 版")
            # 暫存器：名字 -> (是否為 qubit, 編號陣列)
            self.registers = {}
            self.register_packets = []   # 原始 bytes，寫小段電路時直接複製
            for _ in range(self.header['num_registers']):
                kind, length = struct.unpack('<QQ', f.read(16))
                assert kind == 0
                payload = f.read(length)
                self.register_packets.append(struct.pack('<QQ', kind, length) + payload)
                name_len, reg_len = struct.unpack('<II', payload[:8])
                name = payload[8:8 + name_len].decode()
                ids = np.frombuffer(payload[8 + name_len:], dtype='<u4', count=reg_len)
                self.registers[name] = (bool(ids[0] >> 31), ids & 0x7FFFFFFF)
            # 指令種類與各資料陣列在檔案中的起點
            kind, length = struct.unpack('<QQ', f.read(16))
            assert kind == 1 and length == self.header['num_ops']
            self.types_offset = f.tell()
            f.seek(length, 1)
            self.offsets = {}
            for k, name in enumerate(STREAMS):
                kind, length = struct.unpack('<QQ', f.read(16))
                assert kind == k + 2, f'packet 順序不對：{kind}'
                self.offsets[name] = f.tell()
                f.seek(length, 1)

    @property
    def num_ops(self) -> int:
        return self.header['num_ops']

    def _read(self, name: str, start: int, count: int) -> np.ndarray:
        """讀某個資料陣列的第 start 格起 count 格。"""
        if name == 'angle':
            raise NotImplementedError('dqi 不允許 Z_POW，沒有角度資料')
        return np.fromfile(self.path, dtype='<u4', count=count,
                           offset=self.offsets[name] + 4 * start)

    def chunks(self, size: int = 4_000_000, start: int = 0, stop: int | None = None):
        """依序產生 Chunk，每段最多 size 個指令。

        從 start 開始時，要先數過前面用掉多少格，所以會讀一次前面的指令種類。
        """
        stop = self.num_ops if stop is None else stop
        used = dict.fromkeys(STREAMS, 0)
        pos = 0
        while pos < start:   # 跳過前面的指令，只累計各陣列用掉的格數
            n = min(size, start - pos)
            types = np.fromfile(self.path, dtype=np.uint8, count=n,
                                offset=self.types_offset + pos)
            for k, v in stream_counts(types).items():
                used[k] += v
            pos += n
        while pos < stop:
            n = min(size, stop - pos)
            types = np.fromfile(self.path, dtype=np.uint8, count=n,
                                offset=self.types_offset + pos)
            c = stream_counts(types)
            arrays = {k: self._read(k, used[k], c[k]) for k in STREAMS if k != 'angle'}
            for k, v in c.items():
                used[k] += v
            yield Chunk(pos, types,
                        (arrays['qqq0'], arrays['qqq1'], arrays['qqq2']),
                        (arrays['qq0'], arrays['qq1']),
                        arrays['q0'], arrays['b0'], arrays['bc'])
            pos += n

    def segments(self, bounds: list[int]):
        """依序產生 [bounds[k], bounds[k+1]) 這些段的 Chunk（從頭讀一次，不重複讀）。"""
        assert bounds[0] == 0 and list(bounds) == sorted(set(bounds))
        self._used = dict.fromkeys(STREAMS, 0)
        for a, b in zip(bounds[:-1], bounds[1:]):
            yield self._next(a, b)

    def _next(self, a: int, b: int) -> Chunk:
        """接著上一段讀下一段（segments 內部用）：self._used 記住各陣列讀到哪裡。"""
        types = np.fromfile(self.path, dtype=np.uint8, count=b - a, offset=self.types_offset + a)
        c = stream_counts(types)
        arrays = {k: self._read(k, self._used[k], c[k]) for k in STREAMS if k != 'angle'}
        for k, v in c.items():
            self._used[k] += v
        return Chunk(a, types, (arrays['qqq0'], arrays['qqq1'], arrays['qqq2']),
                     (arrays['qq0'], arrays['qq1']), arrays['q0'], arrays['b0'], arrays['bc'])

    def cut_points(self, wanted: list[int], size: int = 4_000_000) -> list[int]:
        """把想切的位置往前挪到最近一個「不在 PUSH_CONDITION 區塊內」的位置。

        回傳的位置 p 表示在第 p 個指令之前切開（0 與 num_ops 一定包含在內）。
        """
        wanted = sorted(set(int(w) for w in wanted if 0 < w < self.num_ops))
        out = [0]
        depth = 0
        last_ok = 0
        k = 0
        for c in self.chunks(size):
            d = np.cumsum((c.types == PUSH).astype(np.int64) - (c.types == POP)) + depth
            depth = int(d[-1])
            ok = np.flatnonzero(d == 0) + c.start + 1   # 在這些位置之前切都可以
            end = c.start + len(c.types)
            while k < len(wanted) and wanted[k] <= end:
                i = np.searchsorted(ok, wanted[k], side='right') - 1
                p = int(ok[i]) if i >= 0 else last_ok
                if p > out[-1]:
                    out.append(p)
                k += 1
            if len(ok):
                last_ok = int(ok[-1])
        if out[-1] != self.num_ops:
            out.append(self.num_ops)
        return out

    def write_registers_only(self, path) -> None:
        """只有暫存器、沒有指令的 .kmb（給模擬器 use_same_registers_as 用）。"""
        e = np.zeros(0, dtype=np.uint32)
        empty = Chunk(0, np.zeros(0, dtype=np.uint8), (e, e, e), (e, e), e, e, e)
        self.write_segment(path, empty, registers=True)

    def write_segment(self, path, chunk: Chunk, registers: bool = True) -> None:
        """把一個 Chunk 存成獨立的 .kmb（保留全部暫存器），給模擬器分段執行。

        呼叫端要保證 chunk 的開頭與結尾都不在 PUSH_CONDITION 區塊內。
        INFO_TAG 只是標記，不影響模擬，這裡直接拿掉（INFO_TAG 不用任何資料陣列）。
        """
        t = chunk.types[chunk.types != INFO_TAG]
        qubit_ids = [a for a in (*chunk.qqq, *chunk.qq, chunk.q) if len(a)]
        bit_ids = [a for a in (chunk.b, chunk.cond) if len(a)]
        regs = self.register_packets if registers else []
        reg_q = [ids for is_q, ids in self.registers.values() if is_q] if registers else []
        reg_b = [ids for is_q, ids in self.registers.values() if not is_q] if registers else []
        num_qubits = max([int(a.max()) + 1 for a in qubit_ids + reg_q] or [0])
        num_bits = max([int(a.max()) + 1 for a in bit_ids + reg_b] or [0])
        c = stream_counts(t)
        header = MAGIC + struct.pack(
            HEADER_FMT, 2, num_qubits, num_bits, len(regs), len(t),
            c['qqq0'], c['qq0'], c['q0'], c['b0'], c['bc'], 0, 0, 0)
        with open(path, 'wb') as f:
            f.write(header)
            for p in regs:
                f.write(p)
            f.write(struct.pack('<QQ', 1, len(t)))
            f.write(t.tobytes())
            data = [*chunk.qqq, *chunk.qq, chunk.q, chunk.b, chunk.cond]
            for k, arr in enumerate(data):
                f.write(struct.pack('<QQ', k + 2, 4 * len(arr)))
                f.write(arr.astype('<u4').tobytes())
            f.write(struct.pack('<QQ', 10, 0))            # 沒有角度
            f.write(struct.pack('<QQQ', 11, 8, 0))        # 沒有 INFO_TAG
