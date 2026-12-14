"""把產生器吐出來的 DIV2（正向 + 反算）接回 e7528f5d，寫成 .kmb。

接法：原電路[:3940] + 正向 + 原電路[5619:26834] + 反算 + 原電路[29549:]
（tools/kmb_edit.py 的 KmbWriter 不寫 Z_POW 的角度，invsqrt 用不了，所以這裡走 kickmix 自己的文字格式。）

x = 1、2、3 的特例：原電路在轉相位那一段會改動鏈與除數的線，所以這三個 x 反算時重算出來的進位
和正向不同。原電路用三個 parity 位元（b475、b476、b477，分別在三個地方補 Z／CZ）把差額補回來，
哪個正向 HMR 位元要算進哪個 parity 是跟著電路走的。改了 DIV2 就要重新推導（--rederive，預設在
正向文字和原電路不同時自動做）：模擬 x = 1、2、3，對每個正向位元解一個 3×3 的 GF(2) 方程。

用法：
  uv run python tools/invsqrt_gen/build.py out/invsqrt_gen/div2-same.kmb               # 預設參數（與原電路等價）
  uv run python tools/invsqrt_gen/build.py out/invsqrt_gen/div2-revw6.kmb --rev-wires 6  # 反算一般輪少用 1 條進位線
  uv run python tools/invsqrt_gen/build.py out/invsqrt_gen/div2-r17.kmb --rounds 17    # 少做最後一輪（算術會變）
  uv run python tools/invsqrt_gen/build.py out/invsqrt_gen/div2-t18hi.kmb --tail-cin 18:hi   # 第 18 輪的 AND 換成一條線
  uv run python tools/invsqrt_gen/build.py out/invsqrt_gen/div2-dropd1.kmb --drop-div 1      # 每一列丟掉除數最低 1 位
輸出旁邊會多一個 .json，記下新電路裡正向／反算階段的指令範圍（給 check.py 的 --stage 用）。

注意：算術有變的版本（--rounds、--tail-cin、--drop-div）在 x ≤ 255 的少數輸入上 x 會還原失敗：
原電路後面幾段（平移／轉相位、主除法交接處）對很小的 x 有照原本數值調好的特例，這支工具沒有重做它們。
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from pathlib import Path

import kickmix as km
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import div2  # noqa: E402
from simlib import BASE, circuit, load, read_all, sample_xs, start  # noqa: E402

PARITY = {'b475': 'Z q19 if b475', 'b476': 'Z q19 if b476', 'b477': 'CZ q19 q35 if b477'}


def bits_in(lines):
    out = set()
    for s in lines:
        out.update(int(b) for b in re.findall(r'\bb(\d+)', s))
    return out


def hmr_bits(lines):
    """{位元: (行號, qubit)}，只看無條件的 HMR。"""
    out = {}
    for i, s in enumerate(lines):
        m = re.fullmatch(r'HMR q(\d+) b(\d+)', s)
        if m:
            out[int(m.group(2))] = (i, int(m.group(1)))
    return out


def rederive(new, fa, fwd_len, ra2, rev_len, seed=5):
    """重新推導 new 裡 DIV2 正向位元的 parity 歸屬；回傳 (新的指令行, 報告)。"""
    fh = {b: (fa + i, q) for b, (i, q) in hmr_bits(new[fa:fa + fwd_len]).items()}
    # 拿掉舊的歸屬
    pat = re.compile(r'BIT_INVERT (b47[567]) if b(\d+)')
    drop = [i for i, s in enumerate(new) if (m := pat.fullmatch(s)) and int(m.group(2)) in fh]
    assert all(i > fa + fwd_len and i < ra2 for i in drop)
    ins = min(drop)
    dropset = set(drop)
    body = [s for i, s in enumerate(new) if i not in dropset]
    off = lambda i: i - sum(1 for d in drop if d < i)   # noqa: E731
    ra3 = off(ra2)
    rz = {}
    for i in range(ra3, ra3 + rev_len):
        m = re.fullmatch(r'Z q(\d+) if b(\d+)', body[i])
        if m and int(m.group(2)) in fh:
            rz.setdefault(int(m.group(2)), []).append((i, int(m.group(1))))
    chan = {name: body.index(line) for name, line in PARITY.items()}
    assert ins <= min(chan.values())
    pts = sorted(set([v[0] for v in fh.values()] + [i for u in rz.values() for i, _ in u] + list(chan.values())))
    xs = np.concatenate([np.array([1, 2, 3] * 4, dtype=np.uint64), np.arange(4, 2048, dtype=np.uint64),
                         sample_xs(4096, seed)])
    sim = start(xs, seed)
    vals = {}
    prev = 0
    for p in pts:
        sim.do(km.Circuit('\n'.join(body[prev:p])))
        prev = p
        vals[p] = read_all(sim)
    v = {'b475': vals[chan['b475']][19], 'b476': vals[chan['b476']][19],
         'b477': vals[chan['b477']][19] & vals[chan['b477']][35]}
    names = list(PARITY)
    add = []
    report = {'special_x': sorted(set(int(x) for x in xs[np.any([v[n] for n in names], axis=0)])),
              'unsolved': [], 'members': {n: [] for n in names}}
    broken = set()
    for b in sorted(fh):
        if b not in rz:
            continue   # 當場就用 CZ 補掉的（尾段的 AND），不用管
        i, q = fh[b]
        d = vals[i][q].copy()
        for j, qq in rz[b]:
            d ^= vals[j][qq]
        best = None
        for combo in itertools.product((0, 1), repeat=3):
            pred = np.zeros_like(d)
            for n, use in zip(names, combo):
                if use:
                    pred ^= v[n]
            miss = pred != d
            if best is None or miss.sum() < best[0]:
                best = (int(miss.sum()), combo, miss)
        combo = best[1]
        if best[0]:
            # 三個 parity 補不起來：這些 x 的反算和正向對不上（相位會錯），照最接近的解繼續
            bad = sorted(set(int(x) for x in xs[best[2]]))
            report['unsolved'].append({'bit': b, 'x': bad[:8]})
            broken.update(bad)
        for n, use in zip(names, combo):
            if use:
                add.append(f'BIT_INVERT {n} if b{b}')
                report['members'][n].append(b)
    report['broken_x_in_sample'] = sorted(broken)
    report['unsolved_bits'] = len(report['unsolved'])
    report['unsolved'] = report['unsolved'][:5]
    return body[:ins] + add + body[ins:], report


def build(params: div2.Params, base=BASE, force_rederive=False):
    decl, ops = load(base)
    fwd, rev, rounds = div2.emit(params)
    (fa, fb), (ra, rb) = div2.FWD_RANGE, div2.REV_RANGE
    # 基底要是 e7528f5d／19ac00a3 這一族：階段的頭尾指令要對得上
    assert (ops[fa], ops[fb - 1], ops[ra], ops[rb - 1]) == ('CX q14 q26', 'HMR q27 b242', 'X q14', 'SWAP q26 q14'), \
        '基底電路的 DIV2 範圍對不上'
    orig_fwd_bits = set(hmr_bits(ops[fa:fb]))
    rest = ops[:fa] + ops[fb:ra] + ops[rb:]
    rest_np = [s for s in rest if not (s.startswith('BIT_INVERT b47') and int(s.split(' if b')[1]) in orig_fwd_bits)]
    clash = (bits_in(fwd) | bits_in(rev)) & bits_in(rest_np)
    assert not clash, f'bit 撞號：{sorted(clash)[:10]}'
    new = ops[:fa] + fwd + ops[fb:ra] + rev + ops[rb:]
    ra2 = ra - (fb - fa) + len(fwd)
    info = {
        'base': str(base), 'n_rounds': params.n_rounds, 'div': params.div, 'tail_cin': params.tail_cin, 'rev_wires': params.rev_wires, 'rev_spooky': params.rev_spooky,
        'fwd_range': [fa, fa + len(fwd)], 'rev_range': [ra2, ra2 + len(rev)],
        'fwd_ccx_static': div2.count(fwd), 'rev_ccx_static': div2.count(rev),
        'orig_fwd_ccx_static': div2.count(ops[fa:fb]), 'orig_rev_ccx_static': div2.count(ops[ra:rb]),
        'fwd_text_identical': fwd == ops[fa:fb], 'rev_text_identical': rev == ops[ra:rb],
    }
    if force_rederive or fwd != ops[fa:fb]:
        n0 = len(new)
        new, rep = rederive(new, fa, len(fwd), ra2, len(rev))
        shift = len(new) - n0
        info['rev_range'] = [ra2 + shift, ra2 + shift + len(rev)]
        info['parity'] = rep
    info['num_ops'] = len(new)
    return decl, new, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--rounds', type=int, default=18, help='DIV2 做幾輪（原電路 18）')
    ap.add_argument('--drop-div', type=int, default=0, help='每一列丟掉除數最低幾位（原電路 0）')
    ap.add_argument('--rederive', action='store_true', help='強制重新推導 parity 歸屬')
    ap.add_argument('--tail-cin', default='', help='尾段進位輸入的做法，例如 18:hi,17:lo（見 div2.Params.tail_cin）')
    ap.add_argument('--rev-wires', type=int, default=7, help='反算一般輪最多幾條進位線（原電路 7；6 = 每輪多 1 個 Toffoli）')
    ap.add_argument('--rev-spooky', action='store_true', help='配合 --rev-wires 6：量到 1 才重算（每輪期望 +0.5）')
    args = ap.parse_args()
    p = div2.Params(n_rounds=args.rounds)
    p.rev_wires = args.rev_wires
    p.rev_spooky = args.rev_spooky
    p.tail_cin = {int(a): b for a, b in (t.split(':') for t in args.tail_cin.split(',') if t)}
    if args.drop_div:
        p.div = p.div[args.drop_div:]
        p.fwd_carry = {}
    decl, new, info = build(p, force_rederive=args.rederive)
    c = circuit(decl, new)
    assert c.num_qubits == 36, c.num_qubits
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    c.to_file(str(out), format='kmb')
    out.with_suffix('.json').write_text(json.dumps(info, indent=1))
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
