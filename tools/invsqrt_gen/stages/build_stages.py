"""把 stages/ 底下各段的產生器吐出來的指令接回 e7528f5d，寫成 .kmb，並統計「自己產生的 Toffoli 佔多少」。

目前接的段（e7528f5d 的指令範圍）：
  div1_fwd   [2103, 3940)    DIV1 正向，div1.py 全部由參數產生
  div2_fwd   [3940, 5619)    DIV2 正向，上一輪的 ../div2.py
  main_fwd   [6930, 8701)    主除法正向的規則列（17 列），main_fwd.py
  main_fwd_tail [8701, 9015) 主除法正向尾段（ctl q3 q2 q1 q0 q31 的窄列，mux 進位），main_fwd_tail.py
  main_rev_tail [12130, 12340) 主除法反算的窄列 ctl q31 q0 q1（rev_rows 引擎，mux／D 線進位輸入），main_rev2.py
  main_rev   [12689, 21122)  主除法反算的規則列（15 列：ctlinv q4、ctlcin q5、full q6..q35），
                             main_rev2.py + rev_rows.py（真正的產生器；舊的列樣板 main_rev.py 不再使用）
  div2_rev   [26834, 29549)  DIV2 反算，../div2.py
  div1_rev_hi [30220, 30559)  DIV1 反算的第 13..11 列（c1 由邊界段留著、其餘整條留著，mux 清 c1），div1.py
  div1_rev_mid [30559, 31930) DIV1 反算的第 10..6 列（分段留進位 + 量測後條件式重算），div1.py
  div1_rev_low [32790, 33238) DIV1 反算的第 2、1 列，div1.py
預設參數吐出來的每一段都要和原電路逐字相同（不同就停），所以接回後整份電路和原電路一樣；
--allow-diff 時改成照樣接（給改參數的設計用，之後要跑 check.py 與 ../build.py 的 parity 重推）。

用法：
  uv run python tools/invsqrt_gen/stages/build_stages.py out/invsqrt_gen/stages/gen-same.kmb
輸出旁邊的 .json：每段的範圍、靜態 CCX 數、是否逐字相同，以及靜態 CCX 的自製比例。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import div1  # noqa: E402
import div2  # noqa: E402
import main_fwd  # noqa: E402
import main_fwd_tail  # noqa: E402
import main_rev2  # noqa: E402
from parts import count  # noqa: E402
from simlib import circuit, load  # noqa: E402


VARIANT = {}     # 變體參數（證明產生器是真的：換參數後仍要全部 x 正確）


def segments():
    """[(名稱, (起, 迄), 指令行, 產生方式)]，依位置排序。"""
    f2, r2, _ = div2.emit()
    tp = main_fwd_tail.Params()
    if VARIANT.get('tail_swap'):
        # 變體：q3 列的 mux 改放 q22、兩條進位線對調
        r0 = tp.rows[0]
        r0.t, r0.pair = 22, (27, 22)
    rtp = main_rev2.TailParams()
    if VARIANT.get('tailrev_swap'):
        # 變體：q0 列反算的兩條進位線對調
        rtp.rows = tuple((c, {**kw, 'wires': (34, 22, 27)} if c == 0 else kw) for c, kw in rtp.rows)
    mp = main_rev2.Params()
    if 'rev_wires' in VARIANT:
        mp.wires = tuple(VARIANT['rev_wires'])
        mp.low_rows = tuple((c, {**kw, 'wires': tuple(VARIANT['rev_wires'])}) for c, kw in mp.low_rows)
    return [
        ('div1_fwd', div1.FWD_RANGE, div1.emit_forward()[0], '參數產生'),
        ('div2_fwd', div2.FWD_RANGE, f2, '參數產生'),
        ('main_fwd', main_fwd.GEN_RANGE, main_fwd.emit()[0], '參數產生'),
        ('main_fwd_tail', main_fwd_tail.GEN_RANGE, main_fwd_tail.emit(tp)[0], '參數產生'),
        ('main_rev_tail', main_rev2.TAIL_RANGE, main_rev2.emit_tail(rtp), '參數產生'),
        ('main_rev', main_rev2.GEN_RANGE, main_rev2.emit(mp), '參數產生'),
        ('div2_rev', div2.REV_RANGE, r2, '參數產生'),
        ('div1_rev_hi', div1.REV_HI_RANGE, div1.emit_reverse_hi(**({'order': tuple(VARIANT['hi_order'])}
                                                                   if 'hi_order' in VARIANT else {})), '參數產生'),
        ('div1_rev_mid', div1.REV_MID_RANGE, div1.emit_reverse_mid(), '參數產生'),
        ('div1_rev_low', div1.REV_LOW_RANGE, div1.emit_reverse_low(), '參數產生'),
    ]


def build(allow_diff=False):
    decl, ops = load()
    segs = sorted(segments(), key=lambda s: s[1][0])
    new, info, pos = [], {'segments': []}, 0
    for name, (a, b), lines, how in segs:
        assert a >= pos, name
        same = lines == ops[a:b]
        if not same and not allow_diff and name != 'div2_rev':
            raise SystemExit(f'{name} 和原電路不同')
        new += ops[pos:a]
        start = len(new)
        new += lines
        pos = b
        info['segments'].append({'name': name, 'how': how, 'orig_range': [a, b], 'new_range': [start, len(new)],
                                 'ccx': count(lines), 'orig_ccx': count(ops[a:b]), 'text_identical': same})
    new += ops[pos:]
    tot = count(new)
    gen = sum(s['ccx'] for s in info['segments'])
    info.update(total_ccx_static=tot, generated_ccx_static=gen, generated_fraction_static=round(gen / tot, 4),
                identical_to_base=new == ops, num_ops=len(new))
    return decl, new, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--allow-diff', action='store_true')
    ap.add_argument('--rev-wires', type=int, nargs=3, help='變體：主除法反算列的進位線優先序（例如 34 27 22）')
    ap.add_argument('--hi-order', type=int, nargs=4, help='變體：DIV1 反算第 13..11 列的進位線順序（例如 30 35 34 27）')
    ap.add_argument('--tail-swap', action='store_true', help='變體：主除法正向尾段 q3 列的進位線對調')
    ap.add_argument('--tailrev-swap', action='store_true', help='變體：主除法反算窄列 q0 列的進位線對調')
    args = ap.parse_args()
    if args.tailrev_swap:
        VARIANT['tailrev_swap'] = True
        args.allow_diff = True
    if args.tail_swap:
        VARIANT['tail_swap'] = True
        args.allow_diff = True
    if args.hi_order:
        VARIANT['hi_order'] = args.hi_order
        args.allow_diff = True
    if args.rev_wires:
        VARIANT['rev_wires'] = args.rev_wires
        args.allow_diff = True
    decl, new, info = build(args.allow_diff)
    c = circuit(decl, new)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    c.to_file(str(out), format='kmb')
    out.with_suffix('.json').write_text(json.dumps(info, indent=1, ensure_ascii=False))
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
