"""造 dqi B 類失敗分析用的輸入（issue #69），給 dqi_replay.py --shots-npz 用。

子命令：
  random   <out.npz> --weight W --shots N        同一個 weight 的隨機輸入
  family   <out.npz> --errors fails.json --case K [--shifts 1,2,r]
           每個家族 256 發：同一組位置、隨機值、隨機 M。第 0 族是原位置，其餘是平移 s 或隨機位置（r）。
           「只跟位置有關」的失敗，整個家族都會失敗；這時 256 發都相同的 qubit 就是只跟位置有關的量。
  variants <out.npz> --errors fails.json         每個失敗輸入的變體：換全部值、換一個位置、拿掉一個、
           多加一個、平移、全部值乘常數。看失敗由什麼決定。
  classify <out.npz> --errors fails.jsonl        每個失敗輸入 16 發（原樣 + 15 發同位置隨機值），
           再加 weight 18..35 各一發參考。配 dqi_bfix_state.py classify 用。

fails.json：[{"positions": [...], "values": [...]}, ...]；也接受一行一個的 .jsonl（沒有 positions 的行會略過）。
tags 欄記每發的來源。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dqi_bfix_lib import SPEC, Shots, gf_mul


def load_errors(path: Path) -> list[dict]:
    text = path.read_text().strip()
    rows = json.loads(text) if text.startswith('[') else [json.loads(x) for x in text.splitlines()]
    out, seen = [], set()
    for r in rows:
        if 'positions' not in r:
            continue
        key = (tuple(r['positions']), tuple(r['values']))
        if key not in seen:
            seen.add(key); out.append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['random', 'family', 'variants', 'classify'])
    ap.add_argument('out', type=Path)
    ap.add_argument('--errors', type=Path)
    ap.add_argument('--case', type=int, default=0)
    ap.add_argument('--shifts', default='1,2,r')
    ap.add_argument('--weight', type=int, default=32)
    ap.add_argument('--shots', type=int, default=2048)
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args()
    sh = Shots(np.random.default_rng(args.seed))

    if args.cmd == 'random':
        for _ in range(args.shots):
            sh.add(f'w{args.weight}', sh.random_pos(args.weight), sh.random_vals(args.weight))
    elif args.cmd == 'family':
        pos = np.array(load_errors(args.errors)[args.case]['positions']); w = len(pos)
        for s in ['0'] + [x for x in args.shifts.split(',') if x]:
            p = sh.random_pos(w) if s == 'r' else (pos + int(s)) % SPEC.m
            for _ in range(256):
                sh.add(f'fam{s}', p, sh.random_vals(w))
    elif args.cmd == 'variants':
        for ci, c in enumerate(load_errors(args.errors)):
            pos = np.array(c['positions']); vals = np.array(c['values']); w = len(pos)
            t = f'c{ci}w{w}:'
            for _ in range(4):
                sh.add(t + 'orig', pos, vals)
            for _ in range(40):
                sh.add(t + 'allval', pos, sh.random_vals(w))
            for i in range(w):
                for _ in range(2):
                    p2 = pos.copy(); p2[i] = sh.random_pos(1, avoid=pos)[0]
                    sh.add(t + f'repl{i}', p2, vals)
                sh.add(t + f'drop{i}', np.delete(pos, i), np.delete(vals, i))
            if w < SPEC.max_errors:
                for _ in range(20):
                    sh.add(t + 'add', np.append(pos, sh.random_pos(1, avoid=pos)), np.append(vals, sh.random_vals(1)))
            for s in range(1, 21):
                sh.add(t + f'shift{s}', (pos + s) % SPEC.m, vals)
            for _ in range(10):
                sh.add(t + 'scale', pos, gf_mul(vals, int(sh.random_vals(1)[0])))
            while len(sh.rows) % 256:
                sh.add(t + 'orig', pos, vals)
    else:
        errs = load_errors(args.errors)
        for i, f in enumerate(errs):
            pos = np.array(f['positions']); vals = np.array(f['values']); w = len(pos)
            sh.add(f'F{i}:w{w}:orig', pos, vals)
            for _ in range(15):
                sh.add(f'F{i}:w{w}:allval', pos, sh.random_vals(w))
        for w in range(18, 36):
            sh.add(f'REF:w{w}', sh.random_pos(w), sh.random_vals(w))
        print(f'{len(errs)} 個不重複的失敗輸入')
    sh.save(args.out)


if __name__ == '__main__':
    main()
