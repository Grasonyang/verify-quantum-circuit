"""d856 第 2、3 層（c 取 12／10 點）每一段「新增幾維非線性資訊」，以及每層結尾那塊 196 T 的運算元來源。

輸入：out/dqi_gen/port/d856dump2/state_dumps.npz（見 README 的重現指令；16 個傾印點，2,048 發）。
秩 = 傾印狀態（900 個 qubit 的值，每個是 2,048 位元的向量）加常數向量的 GF(2) 秩。
「新增維度」= 後一點的狀態落在前一點狀態線性包之外的維數；一趟 k 個 GF(4096) 乘法若都帶來新資訊，就是 12k。
用法：.venv/bin/python tools/dqi_gen/port/probe_levels.py > out/dqi_gen/port/probe_levels.txt
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from formtrack import Span, evaluate, load_dump, to_int_cols, track  # noqa: E402

KMX = ROOT / 'out/dqi_gen/conv_lift/kmx/field_2_to_root_1330_phase.kmx'
DUMP = ROOT / 'out/dqi_gen/port/d856dump2/state_dumps.npz'
OFF = 95621692
NS = 2048
ONES = (1 << NS) - 1
# 傾印點（kmx 行號）與兩點之間做了什麼（照 out/dqi_gen/conv_lift/prescan_passes.txt）
PTS = [(749300, ''), (759200, 'L2 q/h 除法：norm 42 + 反元素 126'), (775400, 'L2 三個 m24（q、h0、h1）'),
       (786890, 'L2 e 趟 x9'), (802750, 'L2 payload0 趟 x9'), (815300, 'L2 payload1 趟 x9'),
       (818700, 'L2 結尾 m12（42 T）'), (825250, 'L2 結尾 14 個 ?11（154 T）'),
       (832990, 'L3 r 除法'), (837300, '（線性）'), (848390, 'L3 c 趟 x10'),
       (872300, 'L3 q/h 除法'), (878970, 'L3 e 趟 x7'), (889010, 'L3 payload0 趟 x7'),
       (897240, 'L3 payload1 趟 x7'), (906200, 'L3 結尾 m12 + 14 個 ?11（196 T）')]


def span(vals):
    s = Span()
    s.add(ONES)
    for v in vals:
        s.add(v)
    return s


def rel(vals, base):
    t = Span()
    t.piv = dict(base.piv)
    return sum(t.add(v) for v in vals)


def main():
    C = {p: to_int_cols(load_dump(DUMP, OFF + p)) for p, _ in PTS}
    S = {p: span(C[p]) for p, _ in PTS}
    print('段落（kmx 行號）                        做了什麼                               新增維度  約合字數')
    for (a, _), (b, what) in zip(PTS, PTS[1:]):
        n = rel(C[b], S[a])
        print(f'{a:7d} -> {b:7d}  {what:36s} {n:6d}   {n / 12:5.2f}')

    # 第 2 層結尾 196 T 的運算元：m12 一個 + 14 個 4x4 小乘法
    d, e = 815300, 825250
    ccx, _, _ = track(KMX, d, e)
    q_ccx, _, _ = track(KMX, 775400, 786899)
    qS = span([evaluate(c[1], c[2], C[775400], NS) for c in q_ccx if c[0] >= 775469])
    cstate = S[775400]
    print('\nL2 結尾 196 T 的運算元（以 e 趟的乘數 q 的線性包、e 趟之前的狀態為參照）：')
    groups = [ccx[:42]] + [ccx[42 + 11 * i:42 + 11 * (i + 1)] for i in range(14)]
    for gi, g in enumerate(groups):
        A = span([evaluate(c[1], c[2], C[d], NS) for c in g])
        B = span([evaluate(c[3], c[4], C[d], NS) for c in g])
        print(f'  第 {gi:2d} 塊 {len(g):2d} T：A 維 {len(A) - 1:2d}（不在 e 趟前狀態內 {rel(A.piv.values(), cstate):2d}），'
              f'B 維 {len(B) - 1:2d}（不在 q 的線性包內 {rel(B.piv.values(), qS):2d}）')

    # 第 3 層 c 趟的乘數另一邊（e 的點值）需要的資訊在哪一點才齊
    f_ccx, _, _ = track(KMX, 837300, 848397)
    fB = [evaluate(c[3], c[4], C[837300], NS) for c in f_ccx if c[0] >= 837309]
    for p in (815300, 818700, 825250):
        print(f'L3 c 趟的被乘數落在 {p} 點狀態外的維度：{rel(fB, S[p])}')


if __name__ == '__main__':
    main()
