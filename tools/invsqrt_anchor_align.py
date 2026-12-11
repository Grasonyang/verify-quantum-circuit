"""兩份 invsqrt 電路的 Toffoli 差額落在哪一段？用共有乘積當錨點對齊（issue #63）。

想法：
  `invsqrt_product_match.py` 已經能算出每個 Toffoli 的「乘積指紋」。兩份電路若是同一支產生器
  換參數做出來的，會有一部分乘積完全相同。把這些相同的乘積當成「錨點」（兩邊的同一個時間點），
  在每個錨點比較兩邊累計花了多少 Toffoli：
    - 差額在兩個錨點之間沒變 → 這一段兩邊花的一樣多；
    - 差額變了 → 省（或多花）的 Toffoli 就在這兩個錨點之間。

做法：
  1. 只用「在 A、B 各只出現一次」的共有乘積，避免對到重複計算的地方。
  2. 取 A 指令編號遞增的最長子序列（兩份電路的順序可能局部不同）。
  3. 只在差額變動 >= --min-step 時印一列。

用法：
  .venv/bin/python tools/invsqrt_anchor_align.py A.kmb B.kmb
  .venv/bin/python tools/invsqrt_anchor_align.py A.kmb B.kmb --shots 8192 --min-step 0.5

限制：取樣比對（預設 4096 個 x），不是證明；量測結果是亂數，所以反算段（mirror）的錨點比正向段少。
記憶體 < 300 MB，每份電路約 10 秒。
"""

import argparse
import bisect
import collections

import invsqrt_product_match as pm


def cumulative(prods):
    """[(指令編號, 指紋, 每 shot 次數)] → ([(指令編號, 指紋, 這條之前的累計 Toffoli)], 總數)。"""
    out = []
    total = 0.0
    for index, fp, weight in prods:
        out.append((index, fp, total))
        total += weight
    return out, total


def monotone_chain(pairs):
    """pairs 依 B 的順序排好；回傳 A 指令編號嚴格遞增的最長子序列。"""
    tails, tail_at, prev = [], [], [None] * len(pairs)
    for k, pair in enumerate(pairs):
        j = bisect.bisect_left(tails, pair[1])
        if j == len(tails):
            tails.append(pair[1])
            tail_at.append(k)
        else:
            tails[j] = pair[1]
            tail_at[j] = k
        prev[k] = tail_at[j - 1] if j else None
    chain = []
    k = tail_at[-1] if tail_at else None
    while k is not None:
        chain.append(pairs[k])
        k = prev[k]
    chain.reverse()
    return chain


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--shots", type=int, default=4096)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--min-step", type=float, default=0.75, help="差額變動多少才印一列")
    args = p.parse_args()

    prods_a, _, _ = pm.run(args.a, args.shots, args.seed)
    prods_b, _, _ = pm.run(args.b, args.shots, args.seed)
    cum_a, total_a = cumulative(prods_a)
    cum_b, total_b = cumulative(prods_b)
    count_a = collections.Counter(fp for _, fp, _ in cum_a)
    count_b = collections.Counter(fp for _, fp, _ in cum_b)
    first_a = {fp: (index, c) for index, fp, c in cum_a if count_a[fp] == 1}
    # (B 指令, A 指令, B 累計, A 累計)
    pairs = [(ib, first_a[fp][0], cb, first_a[fp][1]) for ib, fp, cb in cum_b if count_b[fp] == 1 and fp in first_a]
    chain = monotone_chain(pairs)

    print(f"A = {args.a}\nB = {args.b}")
    print(f"每 shot Toffoli：A {total_a:.2f}，B {total_b:.2f}，B−A {total_b - total_a:+.2f}")
    print(f"錨點（兩邊各只出現一次的共有乘積）{len(pairs)} 個，順序一致的 {len(chain)} 個\n")
    print("  B 指令   A 指令   B 累計   A 累計   B−A    這一段：B 花了   A 花了   差")
    last_delta = None
    last = (0, 0, 0.0, 0.0)
    end = (10**9, 10**9, total_b, total_a)
    for pair in chain + [end]:
        delta = pair[2] - pair[3]
        if last_delta is None or abs(delta - last_delta) >= args.min_step or pair is end:
            seg_b, seg_a = pair[2] - last[2], pair[3] - last[3]
            ib = "結尾" if pair is end else f"{pair[0]:6d}"
            ia = "結尾" if pair is end else f"{pair[1]:6d}"
            print(f"  {ib:>6}   {ia:>6}  {pair[2]:7.1f}  {pair[3]:7.1f}  {delta:+6.1f}        {seg_b:7.1f}  {seg_a:7.1f}  {seg_b - seg_a:+6.1f}")
            last_delta = delta
            last = pair


if __name__ == "__main__":
    main()
