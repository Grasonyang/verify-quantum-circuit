"""列樣板：把一段「每列結構相同、只差在鏈的位置與 bit 編號」的指令，抽成以角色表示的樣板，再逐列產生。

角色：
  線  ('C', j)  鏈上相對這一列錨點的第 j 條（span 範圍內；鏈由參數給，換鏈就換線）
      ('Q', q)  固定的線（除數、進位線）
  bit ('P', 池, d)  某個 bit 池在這一列的基底 + d（池由呼叫端分：正向 bit、反算新發的 bit…）
      ('B', b)  固定的 bit（全域 parity 之類）
每列每個池的基底取「這一列用到的最小編號」；learn() 會檢查每一列用同一個樣板產生後和原電路逐字相同。
"""
from __future__ import annotations

import re

TOK = re.compile(r'\b([qb])(\d+)\b')


def to_template(lines, chain, anchor, bases, pool, span=(-99, 99)):
    """pool(b) 回傳 bit 所屬的池名（None = 固定 bit）；bases = {池名: 這一列的基底}。"""
    pos = {q: i for i, q in enumerate(chain)}
    out = []
    for s in lines:
        parts = []
        last = 0
        for m in TOK.finditer(s):
            parts.append(s[last:m.start()])
            kind, v = m.group(1), int(m.group(2))
            if kind == 'q':
                j = pos.get(v, 10**6) - anchor
                role = ('C', j) if span[0] <= j <= span[1] else ('Q', v)
            elif pool(v) is not None:
                role = ('P', pool(v), v - bases[pool(v)])
            else:
                role = ('B', v)
            parts.append(role)
            last = m.end()
        parts.append(s[last:])
        out.append(parts)
    return out


def instantiate(tpl, chain, anchor, bases):
    lines = []
    for parts in tpl:
        buf = []
        for x in parts:
            if isinstance(x, str):
                buf.append(x)
            else:
                k, v = x[0], x[-1]
                if k == 'C':
                    buf.append(f'q{chain[anchor + v]}')
                elif k == 'Q':
                    buf.append(f'q{v}')
                elif k == 'P':
                    buf.append(f'b{bases[x[1]] + v}')
                else:
                    buf.append(f'b{v}')
        lines.append(''.join(buf))
    return lines


def bits_of(lines):
    return [int(m.group(2)) for s in lines for m in TOK.finditer(s) if m.group(1) == 'b']


def pool_bases(lines, pool):
    """每個池在這段裡用到的最小 bit。"""
    out = {}
    for b in bits_of(lines):
        k = pool(b)
        if k is not None:
            out[k] = min(out.get(k, b), b)
    return out


def learn(ops, blocks, chain, pool, ref=0, span=(-99, 99)):
    """blocks = [(起, 迄, 錨點)]；用第 ref 塊當樣板。回傳 (樣板, [(錨點, 基底)], 每塊是否逐字相同)。"""
    a, b, anc = blocks[ref]
    tpl = to_template(ops[a:b], chain, anc, pool_bases(ops[a:b], pool), pool, span)
    params, ok = [], []
    for a, b, anc in blocks:
        bases = pool_bases(ops[a:b], pool)
        params.append((anc, bases))
        try:
            ok.append(instantiate(tpl, chain, anc, bases) == ops[a:b])
        except (KeyError, IndexError):
            ok.append(False)
    return tpl, params, ok
