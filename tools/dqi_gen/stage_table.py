"""把一份 dqi.kmb 依階段切開，算每段的 Toffoli、峰值 qubit 與「怎麼擦掉中間值」的統計。

階段邊界有三種來源（可混用）：
- --tags：電路裡的 INFO_TAG（hooks/stage_tags.py 寫的 "@dg:+名稱"／"@dg:-名稱"），每個指令記到最內層的階段。
- --cuts 名稱:位置,名稱:位置,...：直接給指令位置（沒有原始碼的電路，例如 d856 用 Tony 的階段表）。
- --tcuts 名稱:N,...：在「全電路第 N 個 Toffoli 之後」切一刀，之後的指令叫這個名稱（例如 d856 正向主體裡 chain／expand 的分界）。

每段輸出：
  T        靜態 Toffoli 類指令數（CCX、CCZ、CSWAP）
  T_cond   其中帶古典條件的（條件為假時不計費）
  peak     這段裡 live qubit 的最大值（live：第一次被碰到起，到 HMR／R 為止；S 暫存器一開始就算 live）
  T@peak   live 等於全電路峰值時執行的 Toffoli 數
  HMR      量測歸零的次數（＝用量測擦掉、不花 Toffoli 的中間值個數）
  CZ_if    帶古典條件的 CZ／Z（量測後補相位的閘）
  T->S     目標是 S 暫存器線的 CCX（原地算進症狀線）
  hmr/T    HMR ÷ T：每個 Toffoli 平均配幾次量測擦除（越高越接近「算完就量掉」）

用法：
    python tools/dqi_gen/stage_table.py <dqi.kmb> --tags --out out/dqi_gen/tables/ml_base.json
    python tools/dqi_gen/stage_table.py <d856.kmb> --cuts fwd:82247929,... --out ...
記憶體：每段 400 萬個指令，約 1 GiB 以內。
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kmb_stream import HAS_COND, INFO_TAG, POP, PUSH, QMASK, HAS_1Q, HAS_2Q, HAS_3Q, Kmb  # noqa: E402

HMR = (0x50, 0xD0)
RESET = (0x12, 0x92)


def read_tags(kmb: Kmb) -> list[str]:
    """讀 INFO_TAG 的字串（packet 11：個數、每個字串的結尾位移、字元）。"""
    n = kmb.header['num_info_tags']
    if n == 0:
        return []
    with open(kmb.path, 'rb') as f:
        f.seek(kmb.offsets['angle'] - 16)
        _, length = struct.unpack('<QQ', f.read(16))
        f.seek(length, 1)
        kind, length = struct.unpack('<QQ', f.read(16))
        assert kind == 11
        data = f.read(length)
    cnt = struct.unpack('<Q', data[:8])[0]
    assert cnt == n
    ends = np.frombuffer(data, '<u8', n, 8)
    chars = data[8 + 8 * n:]
    out, a = [], 0
    for e in ends:
        out.append(chars[a:int(e)].decode())
        a = int(e)
    return out


# stage_tags.py 用的階段名（其餘標記都當成構造函式）
STAGES = {'gauge_open', 'key_fwd', 'conv_fwd', 'finish_fwd', 'scan', 'finish_ret', 'conv_ret', 'key_ret', 'gauge_close',
          'geometry', 'extract_fwd', 'extract_ret', 'tailgauge_fwd', 'tailgauge_ret', 'endnode_fwd', 'endnode_ret',
          'synth_fwd', 'synth_ret'}


# 通用的乘法函式：--leaf 時不拿它們當構造名（名稱後面加 * 表示 Toffoli 花在乘法裡）
GENERIC = {'accumulate_product', 'xor_product', 'phase_product', '_emit_same_source_product', 'xor_same_source_product',
           'product', 'parity_pivot'}


def tag_spans(kmb: Kmb, tags: list[str], stages=None, stage_depth=2):
    """由 +／- 標記算出一串 (起點, 階段名)：每個指令屬於最內層的階段。"""
    pos = []
    for c in kmb.chunks():
        pos.extend((np.flatnonzero(c.types == INFO_TAG) + c.start).tolist())
    assert len(pos) == len(tags)
    spans, stack, last_top = [(0, 'pre')], [], 'start'
    for p, t in zip(pos, tags):
        if not t.startswith('@dg:'):
            continue
        kind, name = t[4], t[5:]
        if kind == '+':
            stack.append(name)
        elif kind == '-':
            assert stack and stack[-1] == name, (stack, name)
            stack.pop()
            if stages is None:
                if not stack:
                    last_top = name
            elif name in stages and not [x for x in stack if x in stages]:
                last_top = name
        else:
            continue
        # 沒有標記蓋到的頂層空檔，用「前一個頂層階段」命名
        if stages is None:
            spans.append((p, '/'.join(stack) if stack else f'(after {last_top})'))
        else:
            st = [x for x in stack if x in stages][:stage_depth]
            # 乘法本身（accumulate_product 等）到處都是，改記「誰呼叫它」：取最內層兩個非通用的函式名
            fn = [x for x in stack if x not in stages and x not in GENERIC]
            top = '/'.join(st) if st else f'(after {last_top})'
            leaf = stack[-1] if stack and stack[-1] in GENERIC else ''
            spans.append((p, top + ' :: ' + ('<'.join(reversed(fn[-2:])) if fn else '-') + ('*' if leaf else '')))
    return spans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kmb', type=Path)
    ap.add_argument('--tags', action='store_true')
    ap.add_argument('--cuts', default='')
    ap.add_argument('--tcuts', default='', help='名稱:累計T,...（從整個電路開頭算）')
    ap.add_argument('--merge-depth', type=int, default=0, help='--tags 時只留階段路徑的前幾層（0 = 全部）')
    ap.add_argument('--leaf', action='store_true', help='--tags 時用「頂層階段 :: 最內層函式」當階段名（配 hooks/construct_tags.py）')
    ap.add_argument('--stage-depth', type=int, default=2, help='--leaf 時頂層階段取路徑前幾層')
    ap.add_argument('--q-ref', type=int, default=0, help='另外算「live 超過這個數時執行的 Toffoli」（例如 889）')
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()

    kmb = Kmb(a.kmb)
    nq = kmb.header['num_qubits']
    spans = [(0, 'pre')]
    if a.tags:
        spans = tag_spans(kmb, read_tags(kmb), STAGES if a.leaf else None, a.stage_depth)
    for item in filter(None, a.cuts.split(',')):
        name, p = item.rsplit(':', 1)
        spans.append((int(p), name))
    # --tcuts：先掃一遍指令種類，把「第 N 個 Toffoli 之後」換成指令位置
    tc = sorted((int(x.rsplit(':', 1)[1]), x.rsplit(':', 1)[0]) for x in filter(None, a.tcuts.split(',')))
    if tc:
        seen, k = 0, 0
        for c in kmb.chunks():
            b7 = c.types & 0x7F
            tof = np.flatnonzero((b7 == 0x30) | (b7 == 0x31) | (b7 == 0x32))
            while k < len(tc) and tc[k][0] <= seen + len(tof):
                at = c.start + (int(tof[tc[k][0] - seen - 1]) + 1 if tc[k][0] > seen else 0)
                spans.append((at, tc[k][1]))
                k += 1
            seen += len(tof)
        assert k == len(tc), '累計 Toffoli 數超過電路總數'
    spans.sort(key=lambda x: x[0])

    # S 暫存器（輸入）一開始就是 live
    s_lines = np.zeros(nq, bool)
    for name, (is_q, ids) in kmb.registers.items():
        if is_q:
            s_lines[ids] = True
    alive = s_lines.copy()
    live = int(alive.sum())

    # 階段名 -> 列號；每個 span 對到一列（同名的 span 併在一起）
    span_pos = np.array([s[0] for s in spans])
    order = []
    index = {}
    span_row = np.empty(len(spans), np.int64)
    for i, (_, nm) in enumerate(spans):
        if a.merge_depth:
            nm = '/'.join(nm.split('/')[:a.merge_depth])
        if nm not in index:
            index[nm] = len(order)
            order.append(nm)
        span_row[i] = index[nm]
    nr = len(order)
    LV = 1024                                  # live 值的上限（qubit 數 < 1024）
    assert nq < LV
    acc = {k: np.zeros(nr, np.int64) for k in ('T', 'T_cond', 'HMR', 'CZ_if', 'T_to_S', 'ops', 'CX')}
    peak = np.zeros(nr, np.int64)
    first = np.full(nr, -1, np.int64)
    hist = np.zeros(nr * LV, np.int64)         # (列, live 值) -> Toffoli 數，用來算 T@peak
    depth = 0
    peak_all = 0

    for c in kmb.chunks(4_000_000):
        t = c.types
        n = len(t)
        base = t & 0x7F
        is3 = (t & QMASK) == HAS_3Q
        is2 = (t & QMASK) == HAS_2Q
        is1 = ((t & QMASK) == HAS_1Q)
        # 條件深度（PUSH／POP 區塊內也算有條件）
        d = np.cumsum((t == PUSH).astype(np.int64) - (t == POP)) + depth
        depth = int(d[-1])
        cond = ((t & HAS_COND) != 0) | (d > 0)
        # 每個指令碰到的 qubit 事件
        p3 = np.flatnonzero(is3)
        p2 = np.flatnonzero(is2)
        p1 = np.flatnonzero(is1)
        ev_pos = np.concatenate([p3, p3, p3, p2, p2, p1])
        ev_q = np.concatenate([c.qqq[0], c.qqq[1], c.qqq[2], c.qq[0], c.qq[1], c.q]).astype(np.int64)
        is_reset_op = np.isin(t, HMR + RESET)
        ev_reset = np.concatenate([np.zeros(3 * len(p3) + 2 * len(p2), bool), is_reset_op[p1]])
        o = np.lexsort((ev_pos, ev_q))
        ev_pos, ev_q, ev_reset = ev_pos[o], ev_q[o], ev_reset[o]
        firstev = np.ones(len(ev_q), bool)
        firstev[1:] = ev_q[1:] != ev_q[:-1]
        prev_dead = np.empty(len(ev_q), bool)
        prev_dead[1:] = ev_reset[:-1]
        prev_dead[firstev] = ~alive[ev_q[firstev]]
        delta = np.zeros(n + 1, np.int64)
        np.add.at(delta, ev_pos[~ev_reset & prev_dead], 1)          # 死線被碰到：這個指令起算 live
        np.add.at(delta, ev_pos[ev_reset & ~prev_dead] + 1, -1)      # 量測／重設：下一個指令起不算
        last = np.ones(len(ev_q), bool)
        last[:-1] = ev_q[1:] != ev_q[:-1]
        alive[ev_q[last]] = ~ev_reset[last]
        lv = live + np.cumsum(delta[:n])
        live = int(lv[-1] + delta[n])
        peak_all = max(peak_all, int(lv.max()))

        tof = is3 & np.isin(base, (0x30, 0x31, 0x32))
        tgt_s = np.zeros(n, bool)                # 目標線是 S 線的 CCX
        tgt_s[p3] = s_lines[c.qqq[2]] & (base[p3] == 0x31)
        rid = span_row[np.searchsorted(span_pos, np.arange(c.start, c.start + n), side='right') - 1]
        acc['ops'] += np.bincount(rid, minlength=nr)
        acc['T'] += np.bincount(rid[tof], minlength=nr)
        acc['T_cond'] += np.bincount(rid[tof & cond], minlength=nr)
        acc['HMR'] += np.bincount(rid[np.isin(t, HMR)], minlength=nr)
        acc['CZ_if'] += np.bincount(rid[np.isin(base, (0x10, 0x20)) & cond], minlength=nr)
        acc['CX'] += np.bincount(rid[base == 0x21], minlength=nr)
        acc['T_to_S'] += np.bincount(rid[tgt_s], minlength=nr)
        np.maximum.at(peak, rid, lv)
        hist += np.bincount(rid[tof] * LV + lv[tof], minlength=nr * LV)
        # 每列第一次出現的位置
        u, ui = np.unique(rid, return_index=True)
        new = first[u] < 0
        first[u[new]] = c.start + ui[new]

    hist = hist.reshape(nr, LV)
    rows = {}
    for i, nm in enumerate(order):
        if acc['ops'][i] == 0:
            continue
        rows[nm] = dict({k: int(v[i]) for k, v in acc.items()}, peak=int(peak[i]), first=int(first[i]),
                        T_at_peak=int(hist[i, peak_all]), T_above=int(hist[i, a.q_ref + 1:].sum()) if a.q_ref else 0)
    order = [nm for nm in order if nm in rows]

    total = dict(T=0, T_cond=0, HMR=0, CZ_if=0, T_to_S=0, ops=0, CX=0)
    print(f'{a.kmb}\nqubits={nq} ops={kmb.num_ops} 峰值 live={peak_all}')
    print(f"{'階段':44s} {'T':>8s} {'T_cond':>7s} {'peak':>5s} {'T@peak':>7s} {'HMR':>7s} {'CZ_if':>7s} {'T->S':>7s} {'hmr/T':>6s} {'T>qref':>7s} {'起點':>10s}")
    for nm in order:
        r = rows[nm]
        for k in total:
            total[k] += r[k]
        ratio = r['HMR'] / r['T'] if r['T'] else 0.0
        print(f"{nm:44s} {r['T']:8d} {r['T_cond']:7d} {r['peak']:5d} {r['T_at_peak']:7d} {r['HMR']:7d} {r['CZ_if']:7d} {r['T_to_S']:7d} {ratio:6.2f} {r['T_above']:7d} {r['first']:10d}")
    print(f"{'合計':44s} {total['T']:8d} {total['T_cond']:7d} {peak_all:5d} {sum(r['T_at_peak'] for r in rows.values()):7d} {total['HMR']:7d} {total['CZ_if']:7d} {total['T_to_S']:7d}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(dict(kmb=str(a.kmb), qubits=nq, peak_live=peak_all, order=order, rows=rows, total=total),
                                    indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
