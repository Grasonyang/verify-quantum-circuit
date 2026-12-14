"""看 check.py 存下的 .npz：相位誤差依大小分類、依 k 類別分類，並和參考電路比。

「大誤差」（> 1e-6 圈）不是算術誤差，是相位修補對不上或 x 沒還原；
「小誤差超標」才是算術精度不夠。

用法：uv run python tools/invsqrt_gen/errstat.py out/invsqrt_gen/chk-r17.npz [參考.npz]
"""
import math
import sys

import numpy as np

MAX_X = 3 * (2**10 - 2) ** 2
MASK64 = (1 << 64) - 1


def reference(n):
    rs = [math.isqrt((1 << 130) // x) for x in range(1, n + 1)]
    target = np.array([((r + 1) >> 1) & MASK64 for r in rs], dtype=np.uint64)
    tol = np.array([min(r >> 25, 1 << 63) for r in rs], dtype=np.uint64)
    return target, tol


def main():
    d = np.load(sys.argv[1])
    n = int(d['n'])
    target, tol = reference(n)
    err = (d['theta'] - target).view(np.int64).astype(np.float64)
    tolf = tol.astype(np.float64)
    ratio = np.abs(err) / tolf
    turn = np.abs(err) / 2**64
    xs = np.arange(1, n + 1)
    k = (21 - np.floor(np.log2(xs)).astype(int)) // 2
    gross = turn > 1e-6
    fail = ratio > 1
    print(f'x 共 {n}；超標 {int(fail.sum())}；其中大誤差（>1e-6 圈）{int((fail & gross).sum())}，小誤差超標 {int((fail & ~gross).sum())}')
    ok = ~gross
    print(f'排除大誤差後：最大 誤差/容許 {ratio[ok].max():.4f}（x = {int(xs[ok][np.argmax(ratio[ok])])}），'
          f'最小餘裕 {((tolf - np.abs(err))[ok].min()) / 2**64:.3e} 圈')
    print('大誤差的 x（前 30 個）：', xs[gross][:30].tolist(), '… 最大的', xs[gross][-5:].tolist() if gross.any() else [])
    for kk in range(11):
        s = (k == kk) & ok
        if s.any():
            print(f'  k={kk:2}  x 數 {int(s.sum()):8}  小誤差超標 {int((fail & s).sum()):7}  最大 誤差/容許 {ratio[s].max():8.4f}'
                  f'  大誤差 {int(((k == kk) & gross).sum())}')
    qs = np.quantile(ratio[ok], [0.5, 0.9, 0.99, 0.999])
    print('誤差/容許 的分位數 50% 90% 99% 99.9%：', ' '.join(f'{q:.3f}' for q in qs))
    if len(sys.argv) > 2:
        r = np.load(sys.argv[2])
        rerr = (r['theta'][:n] - target).view(np.int64).astype(np.float64)
        dd = (err - rerr)[ok] / tolf[ok]
        print(f'和參考電路的相位差（單位：容許值）：平均 {dd.mean():+.4f}，標準差 {dd.std():.4f}，最小 {dd.min():+.4f}，最大 {dd.max():+.4f}')


if __name__ == '__main__':
    main()
