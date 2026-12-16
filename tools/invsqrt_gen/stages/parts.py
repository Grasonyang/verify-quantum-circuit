"""各階段產生器共用的列零件（和 div2.py 同一套指令樣板）。

所有零件都只收「線編號 / bit 編號」，吐 kmx 指令行到 Emit。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from div2 import Emit, Pool, comp, uncomp, xall, f_maj, f_top  # noqa: E402,F401


def mux_in(e, ctl, ref, m, s, b, t, xs=False, xt=False, ref_into_ctl=True):
    """t = 近似進位（AND 型多工器）：t ^= (ctl^ref)·(s^m) ^ b。1 個 Toffoli。

    m 先 XOR 進 s，ctl 和 ref 的 XOR 放在 ctl（ref_into_ctl）或 ref 上；xs：s 前後反相；xt：最後 t 反相。
    """
    cw, rw = (ctl, ref) if ref_into_ctl else (ref, ctl)
    e.cx(m, s)
    if xs:
        e.x(s)
    if ref is not None:
        e.cx(rw, cw)
    e.ccx(cw, s, t)
    if ref is not None:
        e.cx(rw, cw)
    if xs:
        e.x(s)
    e.cx(m, s)
    e.cx(b, t)
    if xt:
        e.x(t)


def mux_out(e, ctl, ref, m, s, b, t, bit, xs=False, xt=False, ref_into_ctl=True):
    """mux_in 的反算：HMR + CZ，不花 Toffoli。"""
    cw, rw = (ctl, ref) if ref_into_ctl else (ref, ctl)
    if xt:
        e.x(t)
    e.cx(b, t)
    e.cx(m, s)
    if xs:
        e.x(s)
    if ref is not None:
        e.cx(rw, cw)
    e.hmr(t, bit)
    e.cz_if(cw, s, bit)
    if ref is not None:
        e.cx(rw, cw)
    if xs:
        e.x(s)
    e.cx(m, s)


def count(lines, name='CCX'):
    return sum(1 for s in lines if s.split()[0] == name)
