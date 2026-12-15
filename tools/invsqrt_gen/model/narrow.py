"""除法列的解析與「每列窄 1 位」的電路改寫，以及任一基底電路的正向相位評估。

列（row）= 一串 MAJ（c→a,b→o，o 接下一個的 c）最後接 TOP 或 MAJ。
窄 1 位 = 拿掉最低位的 MAJ（和緊跟的 `X c0`），第二個 MAJ 的進位輸入改用一條現成的線（不花 Toffoli）：
  'a0'  被丟掉的除數位          'b0'  被丟掉的餘數位       'c0'  原本的進位輸入
  加 '~' 前綴 = 該線先 X、用完再 X（進位輸入反相，等於這一列多加/少加 1 個最低位）
第二個 MAJ 後面那個 HMR（量掉第一個 MAJ 的進位線）一起拿掉。

評估（Eng）：gsim 位元切片跑改過的正向（到最後一個 rotation），
相位 = Σ rotation 角度 × 線值 + 常數（常數由原電路的 check.py 結果校準），再用 LP 重調 33 個角度。
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / 'stages'))
import engine  # noqa: E402
import gsim  # noqa: E402
from lift import TPL, match  # noqa: E402
from simlib import MAX_X, ROOT, load  # noqa: E402

BASES = {
    'e7528': (ROOT / 'out/invsqrt_gen/base-e7528f5d.kmb', ROOT / 'out/invsqrt_gen/chk-e7528.npz'),
    'c52e': (Path.home() / '.datasets/vqcc-public/manwithacat-apache-invsqrt-extra/circuits/invsqrt/c52e0b946cdd.kmb',
             ROOT / 'out/invsqrt_gen/model/bases/chk-c52e0b946cdd.npz'),
}


def find_majs(ops, a, b):
    """回傳 [(指令位置, 'MAJ'/'TOP', env)]（只認 MAJ 與 TOP 樣板）。"""
    out = []
    i = a
    while i < b:
        hit = None
        for name in ('MAJ', 'TOP'):
            env = match(ops, i, TPL[name])
            if env is not None:
                hit = (i, name, env)
                break
        if hit:
            out.append(hit)
            i += len(TPL[hit[1]])
        else:
            i += 1
    return out


def parse_rows(ops, a, b):
    """把 [a, b) 裡的 MAJ 串成列。回傳 list of dict：
    majs [(pos, c, a, b, o)]、top (pos, c, a, t) 或 None、x0 (第一個 MAJ 後 `X c0` 的位置或 None)、
    hmr1（第二個 MAJ 之後量掉第一個進位的 HMR 位置或 None）。"""
    items = find_majs(ops, a, b)
    rows = []
    cur = None
    for pos, name, env in items:
        c = env['c']
        if cur is not None and c == cur['last_o']:
            pass
        else:
            cur = {'majs': [], 'top': None, 'last_o': None}
            rows.append(cur)
        if name == 'MAJ':
            cur['majs'].append((pos, env['c'], env['a'], env['b'], env['o']))
            cur['last_o'] = env['o']
        else:
            cur['top'] = (pos, env['c'], env['a'], env['t'])
            cur['last_o'] = None
            cur = None
    for r in rows:
        m = r['majs']
        r['x0'] = None
        r['hmr1'] = None
        if not m:
            continue
        p0, c0 = m[0][0], m[0][1]
        if ops[p0 + 8] == f'X q{c0}':
            r['x0'] = p0 + 8
        if len(m) >= 2:
            p1, o0 = m[1][0], m[0][4]
            if ops[p1 + 8].startswith(f'HMR q{o0} '):
                r['hmr1'] = p1 + 8
    return [r for r in rows if r['majs']]


def narrow_edits(ops, rows, choice):
    """choice：{列序號: (cin, keep_x0)}。回傳 {(起, 迄): [新指令]} 給 Engine.splice 用（同一列一個區段）。"""
    edits = {}
    for ri, (cin, keep_x) in choice.items():
        r = rows[ri]
        m = r['majs']
        assert len(m) >= 2, f'列 {ri} 只有 1 個 MAJ'
        p0, c0, a0, b0, o0 = m[0]
        p1, c1, a1, b1, o1 = m[1]
        assert c1 == o0
        end = (r['hmr1'] + 1) if r['hmr1'] else p1 + 8
        inv = cin.startswith('~')
        w = {'a0': a0, 'b0': b0, 'c0': c0}[cin.lstrip('~')]
        new = []
        if keep_x and r['x0'] is not None:
            new.append(f'X q{c0}')
        if inv:
            new.append(f'X q{w}')
        for s in ops[p1:p1 + 8]:
            t = s.split()
            t = [(f'q{w}' if tok == f'q{c1}' else tok) for tok in t]
            new.append(' '.join(t))
        if inv:
            new.append(f'X q{w}')
        edits[(p0, end)] = new
    return edits


class Eng(engine.Engine):
    """engine.Engine 換成任一基底；正向終點 = 最後一個 rotation 之後。"""

    def __init__(self, name='e7528'):
        base, chk = BASES[name]
        _, self.ops = load(base)
        last = max(i for i, s in enumerate(self.ops) if s.startswith('Z_POW') and engine.is_rot(s.split()[2]))
        self.fwd_end = last + 1
        engine.FWD_END = self.fwd_end
        self.cops = gsim.compile_ops(self.ops)
        self.xs = np.arange(1, MAX_X + 1, dtype=np.uint64)
        self.target, self.tol = engine.reference()
        self.tolf = self.tol.astype(np.float64)
        self._cache = {}
        self.const = None
        self.base_ccx = sum(1 for s in self.ops[:self.fwd_end] if s.split()[0] in ('CCX', 'CCZ', 'CSWAP'))
        self.chk = chk

    def splice(self, edits):
        engine.FWD_END = self.fwd_end
        return super().splice(edits)

    def calibrate(self):
        return super().calibrate(self.chk)

    def evaluate(self, edits, refit=True, rounds=40, exclude=None):
        """exclude：不列入 LP 的 x（布林遮罩；例如 x ≤ 255，那段要另外重推）。"""
        r = self.forward(edits)
        err = self.error(r['theta'])
        st = self.stats(err)
        out = {'d_ccx_fwd': r['d_ccx_fwd'], 'raw': st}
        if refit:
            try:
                _, new, m = self.refit(r['bits'], err, rounds=rounds, exclude=exclude)
                if exclude is not None:
                    new = np.where(exclude, 0.0, new)
                out['margin_turn'] = m / 2**64
                out['fail_after_refit'] = int(((self.tolf - np.abs(new)) < 0).sum())
                rc = self.rot_cost(m)
                out['rot_eq'] = rc[1] if rc else None
            except RuntimeError as ex:
                out['lp_error'] = str(ex)
        out['err'] = err
        return out


if __name__ == '__main__':
    name = sys.argv[1] if len(sys.argv) > 1 else 'e7528'
    e = Eng(name)
    print(e.calibrate())
    rows = parse_rows(e.ops, 0, e.fwd_end)
    for i, r in enumerate(rows):
        m = r['majs']
        print(i, m[0][0], 'n=%d' % len(m), 'top' if r['top'] else '---', 'x0' if r['x0'] else '  ',
              'h1' if r['hmr1'] else '  ', ' a:', ','.join(t[2] for t in m), ' b:', ','.join(t[3] for t in m), ' c0:', m[0][1])
