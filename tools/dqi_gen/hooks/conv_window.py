"""掛鉤：改 conversion 階段的 window 參數（mliston 版固定用 17/14/11，第三個 window 不做 transpose）。

環境變數 DQI_GEN_WINDOW="w,t"：w 是第三個 window（8–11；0 表示不加，只留 17/14），t=1 表示它也做 transpose。
用法：build_mliston.py --hook tools/dqi_gen/hooks/conv_window.py --env DQI_GEN_WINDOW=10,0

2026-12-15 實測：8 組設定（11,1／10,0／10,1／9,0／9,1／8,0／8,1／0,0）的輸出和原版逐位元組相同。
也就是說 889q 產生器裡這個 window 參數是死的：mliston 已經用自己的 conversion 換掉 Syed 的 window 版，
這個掛鉤留著只是當紀錄與範例，不會改變電路。
"""
import os


def after_install(ctx):
    w, t = (int(x) for x in os.environ['DQI_GEN_WINDOW'].split(','))
    import transpose14_window as W
    W.WINDOWS = {17, 14} | ({w} if w else set())
    W.TRANSPOSE_WINDOWS = {17, 14} | ({w} if (w and t) else set())
    # 原本的 assert_bindings 寫死 [11,14,17]／[14,17]，其餘檢查與 window 無關，這裡只放行 window 那一條
    V7 = ctx.V7
    old = V7.assert_bindings

    def relaxed():
        keep = (W.WINDOWS, W.TRANSPOSE_WINDOWS)
        W.WINDOWS, W.TRANSPOSE_WINDOWS = {17, 14, 11}, {17, 14}
        try:
            old()
        finally:
            W.WINDOWS, W.TRANSPOSE_WINDOWS = keep
    V7.assert_bindings = relaxed
    print('DQI_GEN_WINDOW', sorted(W.WINDOWS), sorted(W.TRANSPOSE_WINDOWS), flush=True)
