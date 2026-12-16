"""主除法反算的 full 列：把「本體」（全反相之間那段）換成 k 條進位線的最佳量測型排程。

排程來自 pebble_dp.py 的 MDP 策略（k = 3 時期望 10.25，等於原電路實測）。
策略是「看量測結果決定下一步」，電路裡寫成狀態機：每個可能狀態一個條件 bit A_s，
狀態 s 的動作包在 PUSH_CONDITION A_s 裡；量測後用 BIT_INVERT 組出 A_t0 = A_s∧¬m、A_t1 = A_s∧m。
機率 1 的狀態不加條件。

一列的零件（c_i = 第 i 個進位，c0 = W[0]，第 j 位加 D[j] 到 tgt[j]）：
  第一遍算 c_i    i = 1：div2.r_step0_full；i ≥ 2：div2.r_step（含正向 HMR 的 Z 補相位）
  重算 c_i        r_step 的後半（b 已是還原後的形式）
  清 c_i          c_{i-1} 在：div2.r_unstep（HMR + CZ）
  量測丟 c_i      c_{i-1} 不在：直接 HMR，量到 1 記鬼
  補鬼 i          c_{i-1} 在：Z c_{i-1}、CZ(a⊕c, b⊕a)（Clifford）
用法：
  .venv/bin/python tools/invsqrt_gen/q35/rev2w.py 輸出.kmb [--k 2] [--wires 22 27]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'tools' / 'invsqrt_gen'))
sys.path.insert(0, str(ROOT / 'tools' / 'invsqrt_gen' / 'stages'))
import main_fwd  # noqa: E402
import pebble_dp  # noqa: E402
from div2 import Emit, r_step, r_step0_full, r_top, r_unstep, r_unstep0_full  # noqa: E402
from simlib import circuit, load  # noqa: E402

CHAIN = main_fwd.CHAIN


def find_rows(ops, lo=11620, hi=26834):
    """找出每個 full 列（ctl = CHAIN[10..22]）的本體範圍 (ctl, W, 起, 迄)。"""
    rows = []
    for t1 in range(10, len(CHAIN)):
        ctl = CHAIN[t1]
        W = CHAIN[t1 - 10:t1]
        pat = [f'X q{w}' for w in W]
        hits = [i for i in range(lo, hi) if ops[i:i + 10] == pat]
        if len(hits) != 2:
            continue
        a, b = hits[0] + 10, hits[1]
        if not ops[a].startswith(f'X q{W[0]}'):
            continue
        rows.append((ctl, W, a, b))
    return rows


class Body:
    """一列本體的閘產生器。"""

    def __init__(self, e, W, D, fb, wires, bits):
        self.e, self.W, self.D, self.fb, self.bits = e, W, D, fb, bits
        self.n = len(D)
        self.c0 = W[0]
        self.tgt = W[1:self.n + 1]
        self.top_a, self.top_t = W[self.n + 1], W[self.n + 2]
        self.wires = list(wires)
        self.where = {0: self.c0}      # 進位 i 在哪條線

    def _abc(self, i):
        return self.where[i - 1], self.D[i - 1], self.tgt[i - 1]

    def first(self, i, w):
        e = self.e
        c, a, b = self._abc_pre(i)
        if i == 1:
            r_step0_full(e, c, a, b, w)
        else:
            r_step(e, c, a, b, w, self.fb[i - 2])
        self.where[i] = w

    def _abc_pre(self, i):
        return self.where[i - 1], self.D[i - 1], self.tgt[i - 1]

    def recompute(self, i, w):
        e = self.e
        c, a, b = self._abc(i)
        if i == 1:
            e.cx(a, b); e.cx(c, a); e.x(a); e.ccx(a, b, w); e.x(a); e.cx(c, a); e.cx(a, b); e.cx(c, w); e.x(w)
        else:
            e.cx(a, b); e.cx(c, a); e.ccx(a, b, w); e.cx(c, a); e.cx(a, b); e.cx(c, w)
        self.where[i] = w

    def clear(self, i):
        c, a, b = self._abc(i)
        w = self.where.pop(i)
        if i == 1:
            r_unstep0_full(self.e, c, a, b, w, self.bits())
        else:
            r_unstep(self.e, c, a, b, w, self.bits())
        return w

    def measure(self, i, m):
        w = self.where.pop(i)
        self.e.hmr(w, m)
        return w

    def fix(self, i):
        """補鬼 i 的相位 (-1)^{c_i}，c_{i-1} 在。i ≥ 2。"""
        e = self.e
        c, a, b = self._abc(i)
        e.z(c); e.cx(a, b); e.cx(c, a); e.cz(a, b); e.cx(c, a); e.cx(a, b)

    def top(self):
        r_top(self.e, self.where[self.n], self.top_a, self.top_t, self.fb[self.n - 1])


def compile_policy(n, k):
    """把 MDP 策略展開成 DAG：回傳 (拓撲順序的狀態, 每狀態的動作, 每狀態的機率)。"""
    V, pol, s0 = pebble_dp.solve(n, k)
    prob, order, seen = {}, [], set()

    def dfs(s):
        if s in seen:
            return
        seen.add(s)
        if s in pol:
            for _, t in pol[s][2]:
                dfs(t)
        order.append(s)
    dfs(s0)
    order.reverse()
    pos = {s: i for i, s in enumerate(order)}
    for s in order:
        if s in pol:
            for _, t in pol[s][2]:
                assert pos[t] > pos[s], '策略有環'
    prob[s0] = 1.0
    for s in order:
        if s in pol:
            for p, t in pol[s][2]:
                prob[t] = prob.get(t, 0.0) + prob[s] * p
    return V[s0], order, pol, prob


class Cond:
    """條件 bit 與 PUSH/POP 的小工具。"""

    def __init__(self, e, fresh):
        self.e, self.fresh = e, fresh

    def new(self):
        self.fresh[0] += 1
        return self.fresh[0] - 1


def emit_body(e, W, D, fb, wires, n, k, fresh, plan):
    """plan = compile_policy(n, k) 的結果。fresh = [下一個可用 bit]。

    節點 = (狀態, 線配置)：不同路徑到同一狀態時線配置可能不同，各自一個節點。
    """
    _, order, pol, prob = plan

    def nb():
        fresh[0] += 1
        return fresh[0] - 1
    s0 = order[0]
    lay0 = frozenset({0: W[0]}.items())
    nodes = {s: {} for s in order}       # 狀態 -> {線配置: [條件 bit 或 None, 機率]}
    nodes[s0][lay0] = [None, 1.0]
    for s in order:
        if s not in pol:
            continue
        name, _, tr = pol[s]
        for lay, (cs, pr) in list(nodes[s].items()):
            body = Body(e, W, D, fb, wires, nb)
            body.where = dict(lay)
            if cs is not None:
                e.push(cs)
            h, top, P, G = s
            m = None
            if name == 'fix':
                have = P | {0}
                for i in sorted(G):
                    if i - 1 in have:
                        body.fix(i)
            elif name == 'top':
                body.top()
            elif name.startswith('clr'):
                body.clear(int(name[3:]))
            elif name.startswith('msr'):
                m = nb()
                body.measure(int(name[3:]), m)
            elif name.startswith('c'):
                i = int(name[1:])
                free = [w for w in wires if w not in body.where.values()]
                if i > h:
                    body.first(i, free[0])
                else:
                    body.recompute(i, free[0])
            else:
                raise ValueError(name)
            if cs is not None:
                e.pop()
            nlay = frozenset(body.where.items())
            for idx, (p, t) in enumerate(tr):
                tp = pr * p
                if nlay in nodes[t]:
                    nodes[t][nlay][1] += tp
                    bt = nodes[t][nlay][0]
                else:
                    bt = None if tp >= 1 - 1e-12 else nb()
                    nodes[t][nlay] = [bt, tp]
                if bt is None:
                    continue
                if cs is not None:
                    e.push(cs)
                if len(tr) == 1:
                    e.lines.append(f'BIT_INVERT b{bt}')
                elif idx == 0:      # 量到 0
                    e.lines.append(f'BIT_INVERT b{bt}')
                    e.lines.append(f'BIT_INVERT b{bt} if b{m}')
                else:
                    e.lines.append(f'BIT_INVERT b{bt} if b{m}')
                if cs is not None:
                    e.pop()
    return e


def build(k=2, wires=(22, 27), out=None, base=None):
    decl, ops = load(base) if base else load()
    rows = find_rows(ops)
    _, fbits = main_fwd.emit()
    fb = {ctl: bits for ctl, bits in fbits}
    D = list(range(15, 22))
    plan = compile_policy(len(D), k)
    fresh = [30000]
    new, pos, info = [], 0, []
    for ctl, W, a, b in rows:
        e = Emit()
        emit_body(e, W, D, fb[ctl], wires, len(D), k, fresh, plan)
        new += ops[pos:a]
        info.append({'ctl': ctl, 'orig': [a, b], 'new': [len(new), len(new) + len(e.lines)],
                     'orig_ccx': sum(1 for s in ops[a:b] if s.startswith('CCX')),
                     'ccx': sum(1 for s in e.lines if s.startswith('CCX'))})
        new += e.lines
        pos = b
    new += ops[pos:]
    if out:
        circuit(decl, new).to_file(out)
        Path(out).with_suffix('.json').write_text(json.dumps({'k': k, 'wires': list(wires), 'expected_per_row': plan[0],
                                                              'rows': info}, indent=1))
    return new, info, plan[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--k', type=int, default=2)
    ap.add_argument('--wires', type=int, nargs='+', default=[22, 27])
    args = ap.parse_args()
    new, info, ev = build(args.k, args.wires, args.out)
    print(f'k={args.k}：每列期望 {ev:.4f} Toffoli（模型），列數 {len(info)}')
    for r in info:
        print(r)


if __name__ == '__main__':
    main()
