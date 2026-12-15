"""從某個傾印點（dump）開始，沿 .kmx 追蹤每個 qubit 的「仿射形式」（傾印當下各 qubit 值的 XOR + 常數），
記下區間內每個 CCX 的兩個控制形式與目標。CCX 目標、條件區塊裡被改的 qubit 之後標成未知（None）。

用途：把 d856 某一趟乘法的運算元（A 邊、B 邊）寫成傾印狀態的線性函數，再用重播傾印算出每發的實際值，
做 GF(2) 秩檢定（見 probe_l2.py）。
"""
import numpy as np


def track(path, start, end, nq=900):
    """回傳 (ccx 清單, 終點時的 row, const)。ccx 每項 = (行號, formA, constA, formB, constB, 目標)。
    form 是 Python int（第 q 位 = 傾印時 qubit q 的值），None 表示已經不是傾印狀態的線性函數。"""
    row = [1 << q for q in range(nq)]
    const = [0] * nq
    ccx = []
    depth = 0
    with open(path, 'rb') as f:
        for ln, line in enumerate(f):
            if ln < start:
                continue
            if ln >= end:
                break
            p = line.split()
            op = p[0]
            cond = depth > 0 or (len(p) >= 2 and p[-2] == b'if')
            if op == b'PUSH_CONDITION':
                depth += 1
                continue
            if op == b'POP_CONDITION':
                depth -= 1
                continue
            if op == b'CX':
                a, b = int(p[1][1:]), int(p[2][1:])
                if cond:
                    row[b] = None
                elif row[a] is None or row[b] is None:
                    row[b] = None
                else:
                    row[b] ^= row[a]
                    const[b] ^= const[a]
            elif op == b'SWAP':
                a, b = int(p[1][1:]), int(p[2][1:])
                if cond:
                    row[a] = row[b] = None
                else:
                    row[a], row[b] = row[b], row[a]
                    const[a], const[b] = const[b], const[a]
            elif op == b'X':
                q = int(p[1][1:])
                if cond:
                    row[q] = None
                else:
                    const[q] ^= 1
            elif op == b'CCX':
                a, b, t = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
                ccx.append((ln, row[a], const[a], row[b], const[b], t))
                row[t] = None
            elif op in (b'HMR', b'R'):
                q = int(p[1][1:])
                row[q] = 0
                const[q] = 0
            elif op in (b'BIT_STORE0', b'BIT_INVERT', b'CZ', b'Z', b'CCZ', b'NEG'):
                pass
            else:
                raise ValueError(line)
    return ccx, row, const


def load_dump(npz, key_suffix, nq=900):
    """把 8 個 batch 的傾印接成 (nq, 2048) 的 bool 陣列。"""
    d = np.load(npz)
    keys = sorted((k for k in d.files if k.endswith('_at' + str(key_suffix))), key=lambda k: int(k[1:].split('_')[0]))
    return np.concatenate([np.unpackbits(d[k], axis=1)[:, :256] for k in keys], axis=1).astype(bool)


def to_int_cols(state):
    """每個 qubit 變成一個 Python int（第 s 位 = 第 s 發的值）。"""
    packed = np.packbits(state, axis=1, bitorder='little')
    return [int.from_bytes(packed[q].tobytes(), 'little') for q in range(state.shape[0])]


def evaluate(form, cst, cols, nshots):
    """把形式套到傾印上，得到每發的值（Python int bitset）。"""
    v = (1 << nshots) - 1 if cst else 0
    q = 0
    while form:
        if form & 1:
            v ^= cols[q]
        form >>= 1
        q += 1
    return v


class Span:
    """GF(2) 上 bitset 向量的增量基底（用最高位當主元）。"""

    def __init__(self):
        self.piv = {}

    def reduce(self, v):
        while v:
            h = v.bit_length() - 1
            if h not in self.piv:
                return v
            v ^= self.piv[h]
        return 0

    def add(self, v):
        v = self.reduce(v)
        if v:
            self.piv[v.bit_length() - 1] = v
            return True
        return False

    def __len__(self):
        return len(self.piv)
