"""d856 第 2 層（c 取 12 點那層）的秩檢定：e 那趟只算 9 點，下一層需要的 e 資訊從哪來？

輸入：out/dqi_gen/port/d856dump/state_dumps.npz（dqi_replay.py --dump-at 存的 7 個點，2,048 發）、
     out/dqi_gen/conv_lift/kmx/field_2_to_root_1330_phase.kmx（d856 prescan 段的文字指令）。
做法：把每一趟乘法的運算元寫成「趟前傾印狀態」的線性形式（formtrack.track），套到傾印上得到每發的值，
     再看這些值落在哪個傾印狀態的 GF(2) 線性包裡（+常數）。
用法：.venv/bin/python tools/dqi_gen/port/probe_l2.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from formtrack import Span, evaluate, load_dump, to_int_cols, track  # noqa: E402

KMX = ROOT / 'out/dqi_gen/conv_lift/kmx/field_2_to_root_1330_phase.kmx'
DUMP = ROOT / 'out/dqi_gen/port/d856dump/state_dumps.npz'
OFF = 95621692
P = dict(a=686000, b=705200, c=775400, d=815300, e=825250, f=837300, g=872300)
NS = 2048
ONES = (1 << NS) - 1


def cols_at(key):
    return to_int_cols(load_dump(DUMP, OFF + P[key]))


def state_span(cols, extra=()):
    s = Span()
    s.add(ONES)
    for v in list(cols) + list(extra):
        s.add(v)
    return s


def rel_rank(vals, base):
    """vals 加進 base 後多出幾維（不改 base）。"""
    t = Span()
    t.piv = dict(base.piv)
    return sum(t.add(v) for v in vals)


def pass_operands(start, end, dump_key, cols):
    """區間 [start,end) 內所有 CCX 的 A／B 運算元值（去重後的基底）與目標 qubit。"""
    ccx, _, _ = track(KMX, P[dump_key], end)
    A, B, tg = Span(), Span(), []
    bad = 0
    for ln, fa, ca, fb, cb, t in ccx:
        if ln < start:
            continue
        if fa is None or fb is None:
            bad += 1
            continue
        A.add(evaluate(fa, ca, cols, NS))
        B.add(evaluate(fb, cb, cols, NS))
        tg.append(t)
    return A, B, sorted(set(tg)), bad


def main():
    C = {k: cols_at(k) for k in P}
    # 0. 驗證行號對齊：c→d 之間沒被 CCX 碰過的 qubit，d 的值應等於 c 的形式套值
    _, row, const = track(KMX, P['c'], P['d'])
    ok = sum(1 for q in range(900) if row[q] is not None and evaluate(row[q], const[q], C['c'], NS) == C['d'][q])
    nn = sum(1 for q in range(900) if row[q] is not None)
    print(f'對齊檢查 c→d：{ok}/{nn} 個線性 qubit 吻合')

    base = {k: state_span(C[k]) for k in P}
    print('各傾印點狀態的秩（含常數）：', {k: len(v) for k, v in base.items()})
    for a, b in (('b', 'c'), ('c', 'd'), ('d', 'e'), ('e', 'f'), ('f', 'g')):
        print(f'  {a}→{b}：新增非線性維度 {rel_rank(C[b], base[a])}')

    # 1. 第 2 層 e 趟與兩個 payload 趟（從 c 點追）
    e_A, e_B, e_T, bad = pass_operands(775469, 786899, 'c', C['c'])
    print(f'L2 e 趟：A 維 {len(e_A)}，B 維 {len(e_B)}，目標 qubit {len(e_T)}，未知形式 {bad}')
    p0_A, p0_B, p0_T, bad0 = pass_operands(786899, 802763, 'c', C['c'])
    p1_A, p1_B, p1_T, bad1 = pass_operands(802763, 815378, 'c', C['c'])
    print(f'L2 payload 趟：A 維 {len(p0_A)}/{len(p1_A)}，B 維 {len(p0_B)}/{len(p1_B)}，未知 {bad0}/{bad1}')

    # 2. 第 3 層 c 趟（x10）的運算元：在 f 點的狀態裡
    f_A, f_B, f_T, badf = pass_operands(837309, 848397, 'f', C['f'])
    print(f'L3 c 趟：A 維 {len(f_A)}，B 維 {len(f_B)}，未知 {badf}')
    for k in ('b', 'c', 'd', 'e'):
        print(f'  L3 c 趟 B 邊落在 {k} 點狀態外的維度：{rel_rank(f_B.piv.values(), base[k])}；'
              f'A 邊：{rel_rank(f_A.piv.values(), base[k])}')
    # 3. 第 3 層 e 趟（x7）
    g_A, g_B, g_T, badg = pass_operands(872382, 878980, 'g', C['g'])
    print(f'L3 e 趟：A 維 {len(g_A)}，B 維 {len(g_B)}，未知 {badg}')
    for k in ('d', 'e', 'f'):
        print(f'  L3 e 趟 B 邊落在 {k} 點狀態外的維度：{rel_rank(g_B.piv.values(), base[k])}')


if __name__ == '__main__':
    main()
