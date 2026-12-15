"""把一段電路文字「抬」成零件清單（MAJ、TOP、COMP…），方便看出列的結構。

零件的樣板就是 div2.py 裡各個小函式吐出來的指令；認不出來的指令原樣印出。
這支只是閱讀工具，產生器本身不依賴它。

用法：
  uv run python tools/invsqrt_gen/stages/lift.py 2073 3940           # 基底電路的指令範圍
  uv run python tools/invsqrt_gen/stages/lift.py 2073 3940 某.kmb
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simlib import load  # noqa: E402

# 樣板：大寫字母開頭的是變數（線或 bit）
T = {
    'MAJ': 'CX c a|CX c b|CCX a b o|CX c b|CX c a|CX c o|CX a b|CX c b',
    'TOP': 'CX c a|X c|CCX c a t|X c|CX c a|CX c t|X a|CX c a',
    'RSTEPZ': 'CX a b|CX c b|Z c if Bz|CX a b|CX c a|CCX a b o|CX c a|CX a b|CX c o',
    'RSTEP': 'CX a b|CX c b|CX a b|CX c a|CCX a b o|CX c a|CX a b|CX c o',
    'RUN': 'CX c o|CX a b|CX c a|HMR o Bm|CZ a b if Bm|CX c a|CX a b',
    'RTOPZ': 'X a|CX c a|Z c if Bz|X a|X c|CCX c a t|X c|X a|CX c t',
    'RTOP': 'X a|CX c a|X a|X c|CCX c a t|X c|X a|CX c t',
    'RSTEP0': 'X c|CX a b|CX c b|X b|CX a b|CX c a|X a|CCX a b o|X a|CX c a|CX a b|CX c o|X o',
    'RUN0': 'CX c o|X o|CX a b|CX c a|X a|HMR o Bm|CZ a b if Bm|X a|CX c a|CX a b',
    'ANDIN1': 'X d|CCX c d t|X d|X t',
    'ANDIN': 'CX h l|CCX c l t|CX h l|CX l t',
    'ANDOUT1': 'X t|X d|HMR t Bm|CZ c d if Bm|X d',
    'ANDOUT': 'CX l t|CX h l|HMR t Bm|CZ c l if Bm|CX h l',
    'R1STEP': 'CX c a|CX c b|CCX a b o|CX c b|CX c a|CX c o',
    'R1UN': 'Z o if Bz|CX c o|CX c a|CX c b|HMR o Bm|CZ a b if Bm|CX c b|CX c a|CX a b|CX c b',
}
TPL = {k: [s.split() for s in v.split('|')] for k, v in T.items()}
ORDER = ['RSTEP0', 'RUN0', 'R1UN', 'RSTEPZ', 'RTOPZ', 'RSTEP', 'RTOP', 'MAJ', 'TOP', 'RUN', 'R1STEP',
         'ANDOUT1', 'ANDOUT', 'ANDIN1', 'ANDIN']


def toks(line):
    return line.replace(' q', ' ').replace(' b', ' ').split()


def match(ops, i, tpl):
    env = {}
    if i + len(tpl) > len(ops):
        return None
    for j, pat in enumerate(tpl):
        got = toks(ops[i + j])
        if len(got) != len(pat) or got[0] != pat[0]:
            return None
        for p, g in zip(pat[1:], got[1:]):
            if p == 'if':
                if g != 'if':
                    return None
            elif env.setdefault(p, g) != g:
                return None
    # 不同的線變數要對到不同的線
    wires = [v for k, v in env.items() if not k.startswith('B')]
    if len(set(wires)) != len(wires):
        return None
    return env


def lift(ops, base=0):
    """回傳 [(起始指令, 名稱, 參數 dict 或原文)]。"""
    out = []
    i = 0
    while i < len(ops):
        for name in ORDER:
            env = match(ops, i, TPL[name])
            if env is not None:
                out.append((base + i, name, env))
                i += len(TPL[name])
                break
        else:
            out.append((base + i, 'RAW', ops[i]))
            i += 1
    return out


def fold(items):
    """把連續的 X w／CX c w 收成 COMP／UNCOMP／XALL。"""
    out = []
    i = 0
    raw = [(p, n, a) for p, n, a in items]
    while i < len(raw):
        p, n, a = raw[i]
        if n != 'RAW':
            out.append(raw[i]); i += 1
            continue
        # COMP: X w, CX c w ...
        def is_x(k):
            return k < len(raw) and raw[k][1] == 'RAW' and re.fullmatch(r'X q\d+', raw[k][2])

        def is_cx(k):
            return k < len(raw) and raw[k][1] == 'RAW' and re.fullmatch(r'CX q\d+ q\d+', raw[k][2])
        j = i
        ws = []
        ctl = None
        while is_x(j) and is_cx(j + 1):
            w = raw[j][2].split()[1]
            c, t = raw[j + 1][2].split()[1:]
            if t != w or (ctl is not None and c != ctl):
                break
            ctl = c
            ws.append(w); j += 2
        if len(ws) >= 2:
            out.append((p, 'COMP', {'ctl': ctl, 'W': ' '.join(ws)})); i = j
            continue
        j = i
        ws = []
        ctl = None
        while is_cx(j) and is_x(j + 1):
            c, t = raw[j][2].split()[1:]
            w = raw[j + 1][2].split()[1]
            if t != w or (ctl is not None and c != ctl):
                break
            ctl = c
            ws.append(w); j += 2
        if len(ws) >= 2:
            out.append((p, 'UNCOMP', {'ctl': ctl, 'W': ' '.join(ws)})); i = j
            continue
        j = i
        ws = []
        while is_x(j):
            ws.append(raw[j][2].split()[1]); j += 1
        if len(ws) >= 3:
            out.append((p, 'XALL', {'W': ' '.join(ws)})); i = j
            continue
        out.append(raw[i]); i += 1
    return out


def fmt(item):
    p, n, a = item
    if n == 'RAW':
        return f'{p:6} {a}'
    return f'{p:6} {n} ' + ' '.join(f'{k}={v}' for k, v in a.items())


if __name__ == '__main__':
    a, b = int(sys.argv[1]), int(sys.argv[2])
    _, ops = load(sys.argv[3]) if len(sys.argv) > 3 else load()
    items = fold(lift(ops[a:b], a))
    # 連續的 RAW 併成一行
    buf = []
    for it in items:
        if it[1] == 'RAW':
            buf.append(it)
            continue
        if buf:
            print(f'{buf[0][0]:6} ' + ' | '.join(x[2] for x in buf)); buf = []
        print(fmt(it))
    if buf:
        print(f'{buf[0][0]:6} ' + ' | '.join(x[2] for x in buf))
