"""設計評估引擎：給一份「正向電路的改法」，算出全部 3,133,452 個 x 的相位誤差、
用線性規劃重調 33 個角度後的最小餘裕，以及預估成本。

做法：
  1. 正向電路（指令 0..FWD_END）用 gsim 的位元切片模擬，一次算全部 x（約 0.4 秒）。
     改法 = 把某幾段指令換成新的指令行（{(起, 迄): [行...]}）。
  2. 相位 = Σ（每個 Z_POW 的角度 × 那條線的值）+ 常數。常數由原電路校準（calibrate）：
     原電路的總相位（check.py 用 kickmix 量的）減掉正向 Z_POW 的貢獻，對全部 x 是同一個數。
     這裡假設反算半段照新的數值重建（鏡像正確），所以只看正向。
  3. 角度重調：max M s.t. |誤差(x) + Σ 位元_j(x)·δ_j| ≤ tol(x) − M（cutting plane，改寫自 tools/invsqrt_gen/refit.py）。
  4. 成本：C = Toffoli + (T + 33 × (0.56·log2(1/ε) + 5.3)) / 4，ε = π·M/2^64/33；cost = 36 × C。

用法（自我檢查：原電路要重現 check.py 的結果）：
  uv run python tools/invsqrt_gen/model/engine.py
"""
from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import gsim  # noqa: E402
from simlib import MAX_X, ROOT, load  # noqa: E402

OUT = ROOT / 'out' / 'invsqrt_gen' / 'model'
FWD_END = 11700          # 最後一個 rotation 在 11619
N_ROT = 33
BASE_TOFFOLI = 1432.8114019298844      # check.py 量到的 e7528f5d 每 shot Toffoli
BASE_T = 4.502959994281068
MASK64 = (1 << 64) - 1


def reference():
    """官方的目標相位與容許誤差（單位 2^-64 圈），有快取。"""
    f = OUT / 'reference.npz'
    if f.exists():
        z = np.load(f)
        return z['target'], z['tol']
    rs = [math.isqrt((1 << 130) // x) for x in range(1, MAX_X + 1)]
    target = np.array([((r + 1) >> 1) & MASK64 for r in rs], dtype=np.uint64)
    tol = np.array([min(r >> 25, 1 << 63) for r in rs], dtype=np.uint64)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(f, target=target, tol=tol)
    return target, tol


def is_rot(angle):
    return Fraction(angle) % Fraction(1, 4) != 0


def angle_units128(angle):
    """Z_POW 的指數（半圈）→ 2^-128 圈的整數（mod 2^128）。"""
    n, d = (Fraction(angle) / 2).as_integer_ratio()
    return ((n << 129) // d + 1 >> 1) % (1 << 128)


class Engine:
    def __init__(self, base=None):
        _, self.ops = load(base) if base else load()
        self.cops = gsim.compile_ops(self.ops)
        self.xs = np.arange(1, MAX_X + 1, dtype=np.uint64)
        self.target, self.tol = reference()
        self.tolf = self.tol.astype(np.float64)
        self._cache = {}
        self.const = None
        self.base_ccx = sum(1 for s in self.ops[:FWD_END] if s.split()[0] in ('CCX', 'CCZ', 'CSWAP'))

    def state_at(self, cut):
        """原電路在切點的位元切片狀態（快取；回傳複本）。"""
        if cut not in self._cache:
            prev = max([c for c in self._cache if c <= cut], default=0)
            st = self._cache[prev].copy() if prev else gsim.pack_x(self.xs)
            gsim.run(st, self.cops[prev:cut])
            self._cache[cut] = st
        return self._cache[cut].copy()

    def splice(self, edits):
        """edits = {(起, 迄): [新指令行]} → (新的正向指令行, 第一個改動的位置)。"""
        ops = self.ops[:FWD_END]
        out = []
        prev = 0
        for (a, b) in sorted(edits):
            out += ops[prev:a] + list(edits[(a, b)])
            prev = b
        out += ops[prev:]
        first = min((a for a, _ in edits), default=0)
        return out, first

    def forward(self, edits=None, want_state=False):
        """回傳 dict：bits (33, N) uint8、angles、theta（uint64，2^-64 圈）、ccx（正向靜態 Toffoli 數差額）。"""
        edits = edits or {}
        ops, first = self.splice(edits)
        st = self.state_at(first) if first else gsim.pack_x(self.xs)
        rot = []
        gsim.run(st, gsim.compile_ops(ops[first:]), rot_out=rot)
        assert all(m is None for _, _, _, m in rot), '條件區塊裡有 Z_POW'
        # first 之前的 Z_POW（只有改動點在 rotation 之後才會有，這裡不支援）
        assert not any(s.startswith('Z_POW') for s in ops[:first])
        hi = np.zeros(MAX_X, dtype=np.uint64)
        lo = np.zeros(MAX_X, dtype=np.uint64)
        bits, angles = [], []
        for q, ang, v, _ in rot:
            b = gsim.unpack(v, MAX_X)
            u = angle_units128(ang)
            uh, ul = np.uint64(u >> 64), np.uint64(u & MASK64)
            add = b.astype(np.uint64) * ul
            lo += add
            hi += b.astype(np.uint64) * uh + (lo < add).astype(np.uint64)
            if is_rot(ang):
                bits.append(b)
                angles.append(ang)
        theta = hi + (lo >> np.uint64(63))
        ccx = sum(1 for s in ops if s.split()[0] in ('CCX', 'CCZ', 'CSWAP')) - self.base_ccx
        out = {'bits': np.array(bits), 'angles': angles, 'theta_fwd': theta, 'd_ccx_fwd': ccx}
        if self.const is not None:
            out['theta'] = theta + self.const
        if want_state:
            out['state'] = st
        return out

    def calibrate(self, chk=ROOT / 'out' / 'invsqrt_gen' / 'chk-e7528.npz'):
        """用 check.py 量到的原電路總相位定出常數；回傳檢查報告。"""
        z = np.load(chk)
        f = self.forward()
        rb = np.unpackbits(z['bits'], axis=1, count=MAX_X)
        res = z['theta'] - f['theta_fwd']
        vals, cnt = np.unique(res, return_counts=True)
        self.const = vals[np.argmax(cnt)]
        self.base = self.forward()
        return {'rot_bits_differ': int((rb != f['bits']).sum()), 'residual_values': len(vals),
                'const_units': int(self.const), 'const_turn': float(int(self.const) / 2**64),
                'theta_mismatch_x': int((res != self.const).sum())}

    # ------------------------------------------------------------ 誤差與重調
    def error(self, theta):
        return (theta - self.target).view(np.int64).astype(np.float64)

    def stats(self, err):
        ratio = np.abs(err) / self.tolf
        margin = self.tolf - np.abs(err)
        return {'fail_x': int((margin < 0).sum()), 'max_ratio': float(ratio.max()),
                'worst_x': int(np.argmax(ratio)) + 1, 'min_margin_turn': float(margin.min() / 2**64)}

    def refit(self, bits, err, rounds=40, seed_n=4000, verbose=False, exclude=None):
        """回傳 (δ（2^-64 圈）, 新誤差, 最小餘裕（2^-64 圈）)。exclude：不列入限制的 x 的布林遮罩。"""
        tolf = self.tolf
        ok = np.ones(len(err), dtype=bool) if exclude is None else ~exclude
        idx_all = np.flatnonzero(ok)
        r, t = err[idx_all], tolf[idx_all]
        sb = bits[:, idx_all]
        active = set(np.argsort(t - np.abs(r))[:seed_n].tolist())
        # 每個 k 類別（容許值差很多）各放一些，免得一開始漏掉
        lg = np.floor(np.log2(t)).astype(int)
        for v in np.unique(lg):
            w = np.flatnonzero(lg == v)
            active.update(w[np.argsort((t - np.abs(r))[w])[:300]].tolist())
        delta = np.zeros(bits.shape[0])
        new = r
        m_lp = None
        for it in range(rounds):
            idx = np.array(sorted(active))
            delta, m_lp = _solve(sb[:, idx].T.astype(np.float64), r[idx], t[idx])
            new = r.copy()
            for j in range(bits.shape[0]):
                if delta[j]:
                    new += sb[j] * delta[j]
            margin = t - np.abs(new)
            worst = np.argsort(margin)[:3000]
            add = [i for i in worst.tolist() if margin[i] < m_lp - abs(m_lp) * 1e-9 - 1e-3 and i not in active]
            if verbose:
                print(f'  LP 第 {it} 輪：active {len(idx)}，LP 餘裕 {m_lp / 2**64:.4e}，全部 {margin.min() / 2**64:.4e}，加入 {len(add)}', flush=True)
            if not add:
                break
            active.update(add)
        full = err.copy()
        for j in range(bits.shape[0]):
            if delta[j]:
                full += bits[j] * delta[j]
        return delta, full, float((t - np.abs(new)).min())

    @staticmethod
    def rot_cost(margin_units, n_rot=N_ROT):
        """(每個 rotation 的 T 數, 全部 rotation 的 Toffoli 當量)；餘裕 ≤ 0 回傳 None。"""
        if margin_units <= 0:
            return None
        eps = math.pi * margin_units / 2**64 / n_rot
        t = 0.56 * math.log2(1 / eps) + 5.3
        return t, n_rot * t / 4

    def price(self, margin_units, d_tof):
        rc = self.rot_cost(margin_units)
        if rc is None:
            return None
        c = BASE_TOFFOLI + d_tof + BASE_T / 4 + rc[1]
        return {'t_per_rot': rc[0], 'c_per_shot': c, 'cost': 36 * c}


def _solve(s, r, t, bound=2.0**40):
    scale = 2.0**-40
    k, n = s.shape
    c = np.zeros(n + 1)
    c[-1] = -1.0
    ones = np.ones((k, 1))
    a = np.vstack([np.hstack([s, ones]), np.hstack([-s, ones])])
    b = np.concatenate([(t - r) * scale, (t + r) * scale])
    res = linprog(c, A_ub=a, b_ub=b, bounds=[(-bound * scale, bound * scale)] * n + [(None, None)], method='highs')
    if not res.success:
        raise RuntimeError(res.message)
    return res.x[:n] / scale, res.x[-1] / scale


def main():
    import time
    t0 = time.time()
    e = Engine()
    rep = e.calibrate()
    print('校準：', json.dumps(rep, ensure_ascii=False), f'{time.time() - t0:.1f} 秒')
    err = e.error(e.base['theta'])
    st = e.stats(err)
    print('原電路（模型）：', json.dumps(st))
    m0 = (e.tolf - np.abs(err)).min()
    print('原電路成本（模型）：', json.dumps(e.price(m0, 0.0)))
    t0 = time.time()
    delta, new, m = e.refit(e.base['bits'], err, verbose=True)
    print(f'重調後最小餘裕 {m / 2**64:.4e} 圈（原本 {m0 / 2**64:.4e}），{time.time() - t0:.1f} 秒；成本 {json.dumps(e.price(m, 0.0))}')


if __name__ == '__main__':
    main()
