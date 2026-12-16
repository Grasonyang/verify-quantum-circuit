"""反算列的「量測型清進位」最佳排程（期望 Toffoli 數），用 MDP 值迭代求。

模型（一列 = n 個進位 c1..cn + TOP，c0 是鏈上的線、永遠在）：
  算 c_i：要 c_{i-1} 在、有空線；1 個 Toffoli。第一次算 c_i 必須依序（第一遍）。
  清 c_i：c_{i-1} 在 → 量測 + Clifford 補相位，0 個 Toffoli。
         c_{i-1} 不在 → 直接量測；量到 1 就記一個「鬼」在 i（之後 c_{i-1} 在的時候補相位，0 Toffoli）。
         同一位置兩個鬼互相抵銷（XOR）。
  TOP：c_n 在、第一遍做完；1 個 Toffoli（另計）。
  量測結果知道之後才決定下一步（電路裡用條件區塊實現）。
目標：TOP 做過、所有進位清掉、沒有鬼。回傳最小期望 Toffoli 數與策略。
用法：.venv/bin/python tools/invsqrt_gen/q35/pebble_dp.py n k
"""
from __future__ import annotations

import itertools
import sys
from functools import lru_cache


def solve(n, k, iters=400):
    states = []
    for h in range(n + 1):
        for top in (0, 1):
            if top and h < n:
                continue
            for r in range(k + 1):
                for P in itertools.combinations(range(1, h + 1), r):
                    for gm in range(1 << max(0, h - 1)):
                        G = frozenset(i + 2 for i in range(h - 1) if gm >> i & 1)
                        states.append((h, top, frozenset(P), G))
    V = {s: 0.0 if (s[1] and not s[2] and not s[3]) else 1e9 for s in states}
    goal = lambda s: s[1] and not s[2] and not s[3]

    def moves(s):
        h, top, P, G = s
        have = P | {0}
        out = []
        # 補鬼（免費，必做）
        fix = {i for i in G if i - 1 in have}
        if fix:
            return [('fix', 0.0, [(1.0, (h, top, P, G - fix))])]
        if h == n and not top and n in P:
            out.append(('top', 1.0, [(1.0, (h, 1, P, G))]))
        if len(P) < k:
            for i in range(1, min(h + 1, n) + 1):
                if i not in P and i - 1 in have and (i <= h or not top):
                    if i == h + 1 and top:
                        continue
                    nh = max(h, i)
                    out.append((f'c{i}', 1.0, [(1.0, (nh, top, P | {i}, G))]))
        for i in P:
            if i - 1 in have:
                out.append((f'clr{i}', 0.0, [(1.0, (h, top, P - {i}, G))]))
            else:
                G1 = G ^ {i}
                out.append((f'msr{i}', 0.0, [(0.5, (h, top, P - {i}, G)), (0.5, (h, top, P - {i}, G1))]))
        return out

    M = {s: moves(s) for s in states if not goal(s)}
    for _ in range(iters):
        ch = 0.0
        for s, mv in M.items():
            best = min(c + sum(p * V[t] for p, t in tr) for _, c, tr in mv) if mv else 1e9
            ch = max(ch, abs(best - V[s]))
            V[s] = best
        if ch < 1e-12:
            break
    pol = {}
    for s, mv in M.items():
        pol[s] = min(mv, key=lambda m: m[1] + sum(p * V[t] for p, t in m[2]))
    start = (0, 0, frozenset(), frozenset())
    return V, pol, start


def show(V, pol, s, depth=0, maxd=40):
    """沿著策略印出（量測分支展開）。"""
    seq = []
    while s in pol and depth < maxd:
        name, c, tr = pol[s]
        if len(tr) == 2:
            seq.append(f'{name}[0:{V[tr[0][1]]:.3f}|1:{V[tr[1][1]]:.3f}]')
            s = tr[0][1]
        else:
            seq.append(name)
            s = tr[0][1]
        depth += 1
    return ' '.join(seq)


if __name__ == '__main__':
    n, k = int(sys.argv[1]), int(sys.argv[2])
    V, pol, s0 = solve(n, k)
    print(f'n={n} k={k}：最小期望 Toffoli（含 TOP）= {V[s0]:.4f}')
    print('量到 0 的主線：', show(V, pol, s0))
