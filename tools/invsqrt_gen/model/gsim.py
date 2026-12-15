"""位元切片（bitsliced）的古典模擬：一次算全部 x，只追每條線的 0/1，不追相位。

狀態 = (36, 字數) 的 uint64，第 q 列是線 q 在所有 x 上的值（每個 x 佔 1 個位元）。
全部 3,133,452 個 x 只要 48,961 個 uint64，一條閘是一次很短的 numpy 運算，
整段正向電路（約 1 萬條閘）不到 1 秒。這是「把原電路某一段原封不動當函數用」的工具，
設計搜尋時沒有改寫成整數公式的階段就用它接。

量測（HMR）：線歸零；結果位元預設當 0（所有 `if b` 都不執行）。給 rng 就抽隨機結果，
用來確認切點上的古典狀態和量測結果無關。

用法（自我檢查，和 kickmix 的全部 x 軌跡比）：
  uv run python tools/invsqrt_gen/model/gsim.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from simlib import MAX_X, NQ, WIDTH, load  # noqa: E402

CLASSICAL = {'X', 'CX', 'CCX', 'SWAP', 'CSWAP'}
PHASE = {'Z', 'CZ', 'CCZ', 'Z_POW', 'NEG', 'S', 'T'}
_num = re.compile(r'[qb](\d+)')


def compile_ops(ops):
    """文字指令 → (名稱, 參數 tuple, 條件位元或 None)。"""
    out = []
    for s in ops:
        cond = None
        if ' if b' in s:
            s, c = s.split(' if b')
            cond = int(c)
        t = s.split()
        name = t[0]
        if name == 'Z_POW':
            args = (int(t[1][1:]), t[2])
        else:
            args = tuple(int(m.group(1)) for m in map(_num.fullmatch, t[1:]) if m)
        out.append((name, args, cond))
    return out


def pack_x(xs):
    """x 陣列 → (22, 字數) 的位元切片。"""
    xs = np.asarray(xs, dtype=np.uint64)
    n = len(xs)
    pad = (-n) % 64
    out = np.zeros((NQ, (n + pad) // 64), dtype=np.uint64)
    for q in range(WIDTH):
        b = ((xs >> np.uint64(q)) & np.uint64(1)).astype(np.uint8)
        b = np.concatenate([b, np.zeros(pad, dtype=np.uint8)])
        out[q] = np.packbits(b, bitorder='little').view(np.uint64)
    return out


def unpack(row, n):
    """一條線的位元切片 → 長度 n 的 uint8。"""
    return np.unpackbits(row.view(np.uint8), bitorder='little')[:n]


def state_words(st, n):
    """位元切片狀態 → 每個 x 一個 uint64（位元 q = 線 q），和 trace.py 的格式相同。"""
    out = np.zeros(n, dtype=np.uint64)
    for q in range(st.shape[0]):
        out |= unpack(st[q], n).astype(np.uint64) << np.uint64(q)
    return out


def from_words(words):
    """每個 x 一個 uint64 → 位元切片狀態。"""
    n = len(words)
    pad = (-n) % 64
    out = np.zeros((NQ, (n + pad) // 64), dtype=np.uint64)
    for q in range(NQ):
        b = ((words >> np.uint64(q)) & np.uint64(1)).astype(np.uint8)
        b = np.concatenate([b, np.zeros(pad, dtype=np.uint8)])
        out[q] = np.packbits(b, bitorder='little').view(np.uint64)
    return out


def run(st, cops, rng=None, rot_out=None, bits=None):
    """就地執行。rot_out：list，遇到非 Clifford+T 的 Z_POW 時把 (線, 角度字串, 那條線的值) 加進去。

    rng=None：量測結果全 0，條件指令全部跳過（快）。
    rng 給定：每個 HMR 抽隨機結果，條件指令照遮罩執行。bits：沿用的量測位元表（跨段執行時傳同一個 dict）。
    """
    full = ~np.uint64(0)
    if bits is None:
        bits = {}
    stack = []        # 條件遮罩的堆疊
    mask = None       # None = 全部執行
    zero = np.zeros(st.shape[1], dtype=np.uint64)
    for name, a, cond in cops:
        if name == 'PUSH_CONDITION':
            stack.append(mask)
            m = bits.get(cond, zero)
            mask = m if mask is None else (mask & m)
            continue
        if name == 'POP_CONDITION':
            mask = stack.pop()
            continue
        m = mask
        if cond is not None:
            c = bits.get(cond)
            if c is None:
                continue
            m = c if m is None else (m & c)
        if rng is None and (m is not None):
            continue          # 量測結果全 0：條件一定不成立
        if name == 'CX':
            if m is None:
                st[a[1]] ^= st[a[0]]
            else:
                st[a[1]] ^= st[a[0]] & m
        elif name == 'X':
            if m is None:
                st[a[0]] ^= full
            else:
                st[a[0]] ^= m
        elif name == 'CCX':
            v = st[a[0]] & st[a[1]]
            st[a[2]] ^= v if m is None else (v & m)
        elif name == 'SWAP':
            d = st[a[0]] ^ st[a[1]]
            if m is not None:
                d &= m
            st[a[0]] ^= d
            st[a[1]] ^= d
        elif name == 'CSWAP':
            d = (st[a[1]] ^ st[a[2]]) & st[a[0]]
            if m is not None:
                d &= m
            st[a[1]] ^= d
            st[a[2]] ^= d
        elif name == 'HMR':
            if m is None:
                st[a[0]][:] = 0
                if rng is not None:
                    bits[a[1]] = rng.integers(0, 2**64, st.shape[1], dtype=np.uint64)
                else:
                    bits.pop(a[1], None)
            elif rng is not None:
                # 條件區塊裡的量測：只有條件成立的 shot 才量
                st[a[0]] &= ~m
                bits[a[1]] = rng.integers(0, 2**64, st.shape[1], dtype=np.uint64) & m
        elif name == 'BIT_INVERT':
            if rng is not None:
                cur = bits.get(a[0], zero)
                bits[a[0]] = cur ^ (full if m is None else m)
            else:
                raise AssertionError('無條件的 BIT_INVERT：全 0 假設不成立')
        elif name == 'Z_POW':
            if rot_out is not None:
                rot_out.append((a[0], a[1], st[a[0]].copy(), m))
        elif name in ('Z', 'CZ', 'CCZ') and rot_out is not None:
            # 無條件的 Z／CZ／CCZ：半圈 × 各線的 AND（條件式的是量測修補，不算）
            v = st[a[0]].copy()
            for q in a[1:]:
                v &= st[q]
            rot_out.append((a[0], '1', v, m))
        elif name == 'NEG' and rot_out is not None:
            rot_out.append((-1, '1', np.full(st.shape[1], full, dtype=np.uint64), m))
        elif name in PHASE:
            pass
        else:
            raise ValueError(name)
    return st


def main():
    import time

    import trace as T
    _, ops = load()
    cops = compile_ops(ops)
    xs = np.arange(1, MAX_X + 1, dtype=np.uint64)
    cuts = [875, 2104, 3940, 5619, 9240, 10560]
    ref = T.all_x(cuts)
    for label, rng in (('結果全 0', None), ('隨機結果', np.random.default_rng(3))):
        st = pack_x(xs)
        t0 = time.time()
        prev = 0
        bits = {}
        for c in cuts:
            run(st, cops[prev:c], rng, bits=bits)
            prev = c
            w = state_words(st, MAX_X)
            bad = int((w != ref[c]).sum())
            print(f'{label}：切點 {c:6}，和 kickmix 不同的 x：{bad}', flush=True)
        print(f'  {time.time() - t0:.1f} 秒')


if __name__ == '__main__':
    main()
