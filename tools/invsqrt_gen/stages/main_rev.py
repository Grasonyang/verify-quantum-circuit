"""主除法反算的規則列：e7528f5d 的 [14060, 21104)，12 列，每列 587 條指令、結構完全相同。

每列做的事（從原電路抽出，見 main_rev_row.tpl）：把正向那一列的加法在 5 條進位線（q22 q34 q27 …）裡重算、
進位不夠放時先清掉前面的再重算，最後幾個進位用「量到 1 才重算」的做法（PUSH_CONDITION），平均每列約 10.2 個 Toffoli。

樣板裡的記號：
  {C+j}  鏈上相對錨點第 j 條線（錨點 = 前一列的 ctl 在鏈上的位置；鏈 = main_fwd.CHAIN）
  {Qn}   固定的線 qn
  {F+d}  正向那一列的 HMR bit（main_fwd.emit() 給的，第 d 個）
  {A+d}  反算新發的 bit，第一池（每列 44 個，列越後面編號越小）
  {B+d}  反算新發的 bit，第二池（每列 2 個）
參數：哪幾列（錨點範圍）、鏈、兩個 bit 池的起點。預設參數吐出來的和原電路逐字相同。

用法：
  uv run python tools/invsqrt_gen/stages/main_rev.py            # 和原電路比對
  uv run python tools/invsqrt_gen/stages/main_rev.py --extract  # 從原電路重抽樣板（只在換基底電路時用）
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main_fwd  # noqa: E402
import template as T  # noqa: E402
from parts import count  # noqa: E402

GEN_RANGE = (14060, 21104)
TPL_FILE = HERE / 'main_rev_row.tpl'
SPAN = (-10, 1)          # 錨點附近這幾條鏈線用相對位置，其他當固定線


@dataclass
class Params:
    chain: list = field(default_factory=lambda: list(main_fwd.CHAIN))
    anchors: tuple = tuple(range(10, 22))      # q6 .. q30
    a_first: int = 1090                        # 第一列的 A 池起點；每列 -44
    a_step: int = -44
    b_first: int = 1739                        # 第一列的 B 池起點；每列 +2
    b_step: int = 2


def pool(b):
    return 'F' if b < 600 else ('A' if b < 1700 else 'B')


def extract():
    sys.path.insert(0, str(HERE.parent))
    from simlib import load
    _, ops = load()
    a, b = 14060, 14647
    tpl = T.to_template(ops[a:b], main_fwd.CHAIN, 10, T.pool_bases(ops[a:b], pool), pool, SPAN)
    out = []
    for parts in tpl:
        s = ''
        for x in parts:
            if isinstance(x, str):
                s += x
            elif x[0] == 'C':
                s += f'{{C{x[1]:+d}}}'
            elif x[0] == 'Q':
                s += f'{{Q{x[1]}}}'
            elif x[0] == 'P':
                s += f'{{{x[1]}{x[2]:+d}}}'
            else:
                s += f'b{x[1]}'
        out.append(s)
    TPL_FILE.write_text('\n'.join(out) + '\n')
    print('寫了', TPL_FILE, len(out), '行')


def load_tpl():
    return TPL_FILE.read_text().splitlines()


def emit(p: Params | None = None):
    p = p or Params()
    tpl = load_tpl()
    _, fbits = main_fwd.emit()
    fb = {ctl: bits for ctl, bits in fbits}
    lines = []
    for k, anc in enumerate(p.anchors):
        F = fb[p.chain[anc + 1]][0]
        A = p.a_first + p.a_step * k
        B = p.b_first + p.b_step * k

        def sub(m):
            tag = m.group(1)
            if tag[0] == 'C':
                return f'q{p.chain[anc + int(tag[1:])]}'
            if tag[0] == 'Q':
                return f'q{tag[1:]}'
            base = {'F': F, 'A': A, 'B': B}[tag[0]]
            return f'b{base + int(tag[1:])}'
        lines += [re.sub(r'\{([CQFAB][+-]?\d+)\}', sub, s) for s in tpl]
    return lines


def main():
    if '--extract' in sys.argv:
        extract()
        return
    sys.path.insert(0, str(HERE.parent))
    from simlib import load
    _, ops = load()
    lines = emit()
    a, b = GEN_RANGE
    orig = ops[a:b]
    print(f'主除法反算規則列 {len(lines)} 條（原 {len(orig)}），CCX {count(lines)}（原 {count(orig)}），逐字相同 = {lines == orig}')


if __name__ == '__main__':
    main()
