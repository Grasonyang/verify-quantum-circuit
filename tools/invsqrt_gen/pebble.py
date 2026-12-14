"""進位鏈的「期望成本 pebbling」模型：反算一列加法時，進位線不夠要多付幾個 Toffoli。

改寫自這一輪研究的草稿 pebble_mdp.py，多了一條規則（--exorcise）。

模型：一列有 n 個進位 c1..cn，ci 要有 c(i-1) 在線上才能算（1 個 Toffoli）。
  放（place i）：c(i-1) 在線上（或 i = 1），花 1 個 Toffoli。
  拿（remove i）：c(i-1) 在線上 → HMR + CZ，乾淨、免費；
                  c(i-1) 不在 → 只能直接 HMR，一半機率留下一個相位（ghost）。
  清 ghost：
    舊規則：把 ci 重新放回來（放的時候順便補相位），也就是要先有 c(i-1)，再花 1 個 Toffoli 放 ci。
    新規則（--exorcise）：只要 c(i-1) 在線上就能免費補掉，因為
        ci = (a ⊕ c(i-1))(b ⊕ c(i-1)) ⊕ c(i-1)，相位 (-1)^ci 只要一個 CZ 加一個 Z。
目標：每個進位都放過一次（和位元寫好）、最後線上沒有進位、沒有 ghost；同時最多 c 條線。求期望 Toffoli 數的最小值。

用法：
  uv run python tools/invsqrt_gen/pebble.py 7            # n = 7，各種線數，兩種規則並列
"""
import sys

import numpy as np


def solve(n, c, exorcise, iters=400):
    N = 1 << n
    pc = np.array([bin(i).count('1') for i in range(N)])
    P = np.arange(N)[None, :].repeat(N, 0)      # [G, P]
    G = np.arange(N)[:, None].repeat(N, 1)
    valid = ((P & G) == 0) & (pc[P] <= c)
    INF = 1e9
    V = np.full((n + 1, N, N), INF)
    pref = [(1 << m) - 1 for m in range(n + 1)]
    ok = [valid & ((P | G) & ~pref[m] == 0) for m in range(n + 1)]
    V[n][0, 0] = 0.0
    for it in range(iters):
        Vold = V.copy()
        for m in range(n, -1, -1):
            best = V[m].copy()
            for i in range(1, n + 1):
                bit = 1 << (i - 1)
                prevok = ((P & (bit >> 1)) != 0) if i > 1 else np.ones_like(P, bool)
                if i <= m:
                    can = ok[m] & ((P & bit) == 0) & prevok & (pc[P] < c)
                    cand = 1 + V[m][G & ~bit, P | bit]
                    best = np.where(can & (cand < best), cand, best)
                    has = ok[m] & ((P & bit) != 0)
                    clean = V[m][G, P & ~bit]
                    spooky = 0.5 * V[m][G | bit, P & ~bit] + 0.5 * clean
                    cand = np.where(prevok, clean, spooky)
                    best = np.where(has & (cand < best), cand, best)
                    if exorcise:
                        can = ok[m] & ((G & bit) != 0) & prevok
                        cand = V[m][G & ~bit, P]
                        best = np.where(can & (cand < best), cand, best)
                elif i == m + 1:
                    can = ok[m] & prevok & (pc[P] < c)
                    cand = 1 + V[m + 1][G, P | bit]
                    best = np.where(can & (cand < best), cand, best)
            best = np.where(ok[m], best, INF)
            if m == n:
                best[0, 0] = 0.0
            V[m] = best
        if it > 5 and np.abs(np.where(V < INF / 2, V, 0) - np.where(Vold < INF / 2, Vold, 0)).max() < 1e-9:
            break
    return V[0][0, 0]


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    print(f'n = {n} 個進位；每列另外還有 1 個 top 的 Toffoli（不在這個數字裡）')
    for c in range(n, 1, -1):
        a = solve(n, c, False)
        b = solve(n, c, True)
        print(f'  線數 {c}：舊規則 {a:.3f}，新規則 {b:.3f}', flush=True)
