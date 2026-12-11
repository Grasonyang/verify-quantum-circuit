"""大量抽樣找 dqi 的 B 類失敗（issue #69）：照官方 weight 分佈隨機造輸入，用 dqi_replay.py 分段重播。

B 類失敗跟 M 無關（#14、#69），所以 M 用隨機值、不必照官方的 seed 抽。weight 小於 --min-weight
的會被拉到 --min-weight，避開 A 類（weight ≤ 17 必失敗）。

每個 chunk 是一個獨立的 dqi_replay.py 程序（ulimit 由呼叫端設）；同時跑 --procs 個。
每個程序約 0.9 GB（8,192 發的 M 就佔 270 MB），預設 8 個約 7 GB：跑前先 free -g。
4b572141（6,978 萬個指令）在 GB10 上 8 個程序約每秒 1,700–3,000 發。

用法（先 free -g）：
    python tools/dqi_bfix_census.py <dqi.kmb> --workdir <切段暫存> --out fails.jsonl --chunks 160

輸出 jsonl：失敗的輸入一行一個（positions、values、weight），每個 chunk 結束再寫一行 {"done": 發數}。
失敗率 = 失敗行數 / done 的總和。
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from dqi_bfix_lib import Shots, weight_probs

HERE = Path(__file__).resolve().parent


def one_chunk(kmb: Path, workdir: Path, seed: int, n: int, min_weight: int, tmp_root: Path) -> list[dict]:
    rng = np.random.default_rng(seed)
    wp = weight_probs()
    sh = Shots(rng)
    for w in rng.choice(len(wp), size=n, p=wp):
        w = max(int(w), min_weight)
        sh.add(f'w{w}', sh.random_pos(w), sh.random_vals(w))
    tmp = Path(tempfile.mkdtemp(prefix=f'census{seed}_', dir=tmp_root))
    try:
        sh.save(tmp / 'shots.npz')
        del sh
        r = subprocess.run([sys.executable, str(HERE / 'dqi_replay.py'), str(kmb), '--out', str(tmp / 'r'),
                            '--workdir', str(workdir), '--shots-npz', str(tmp / 'shots.npz'), '--group', '16'],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f'seed {seed}: {r.stderr[-400:]}')
        res = json.loads((tmp / 'r' / 'replay.json').read_text())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    rows = [{'seed': seed, 'weight': x['weight'], 'kind': x['kind'], 'positions': x['positions'],
             'values': x['values']} for x in res['failures']]
    rows.append({'seed': seed, 'done': n, 'value_errors': res['value_errors'], 'phase_errors': res['phase_errors']})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('kmb', type=Path)
    ap.add_argument('--workdir', type=Path, required=True, help='dqi_replay.py 的切段暫存資料夾（會重複使用）')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--chunks', type=int, default=8)
    ap.add_argument('--per-chunk', type=int, default=8192)
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--seed0', type=int, default=5000)
    ap.add_argument('--min-weight', type=int, default=18)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # 第一個 chunk 先單獨跑，讓它把切段寫好，之後的程序才不會同時寫同一批檔
    seeds = list(range(args.seed0, args.seed0 + args.chunks))
    fails = shots = 0

    def record(rows):
        nonlocal fails, shots
        with open(args.out, 'a') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')
        fails += sum('positions' in r for r in rows)
        shots += sum(r.get('done', 0) for r in rows)
        print(f'  累計 {shots} 發，失敗 {fails}', file=sys.stderr, end='\r')

    job = lambda s: one_chunk(args.kmb, args.workdir, s, args.per_chunk, args.min_weight, args.out.parent)
    record(job(seeds[0]))
    with ThreadPoolExecutor(args.procs) as pool:
        for rows in pool.map(job, seeds[1:]):
            record(rows)
    rate = fails / max(shots, 1)
    print(f'\n{shots} 發，失敗 {fails}，每發 {rate:.2e}，每 102,400 發 {rate * 102400:.3f} 個')


if __name__ == '__main__':
    main()
