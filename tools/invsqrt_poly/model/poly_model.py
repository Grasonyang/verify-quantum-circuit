"""Gemini 文章 4.1 節「256 筆查表＋置中分段二次多項式」的位元精確定點模型。

每一步都是整數運算（numpy int64／uint64），誤差的定義和官方驗證程式
verify_submission_invsqrt.py 完全一樣：相位以 2^-64 圈為單位，
target = round(floor(2^65/√x) / 2)，tol = floor(2^65/√x) >> 25，
error = (theta − target) 當作有號 int64，過關條件 |error| ≤ tol。

管線（x 是 22 位元整數，1 ≤ x ≤ 3,133,452）：
  1. e = floor(log2 x)，M = x << (21 − e) ∈ [2^21, 2^22)，q = e >> 1，r = e & 1
  2. j = M 的 bits (20 .. 21−k)（k 個高小數位），idx = r·2^k + j（S = 2^(k+1) 個區間）
     tail = M 的低 T = 21 − k 位
  3. 置中＋一補數有號大小：half = 2^(T−1)，s = [tail < half]（1 表示負），
     a = tail − half（s=0）或 half − 1 − tail（s=1），a 有 T−1 位
  4. 霍納：
       A2 = a 的前 u2 位（可選再接一個常數 1/2 LSB）；T2 = mult(c2, A2) 截到 2^-(L1+g2)
       S1 = c1·2^g2 − T2（s=0）或 + T2（s=1）
       A1 = a 的前 u1 位（可選再接一個常數 1/2 LSB）；P = mult(S1, A1) 截到 2^-(L0+g1)
       Y  = c0·2^g1 − P（s=0）或 + P（s=1），Y 的 LSB = 2^-(L0+g1)
  5. 依 q 右移：Z = floor(Y · 2^(cut − L0 − g1 − q))，相位 = Z · 2^-cut 圈（mod 1）
  6. rotation：權重 2^-4 .. 2^-cut 的位元各一個（cut − 3 個），2^-3 是 T，2^-1、2^-2 是 Clifford

係數的縮放（文章的 (w0, w1, w2)）：
  C0 = c0 · 2^-L0，L0 = w0
  |C1| = c1 · 2^-L1，L1 = k + 2 + w1（|C1| < 2^-(k+2)）
  C2 = c2 · 2^-L2，L2 = 2k + 3 + w2（C2 < 2^-(2k+3)）

用法見 NOTES.md。主要指令：
  .venv/bin/python tools/invsqrt_poly/model/poly_model.py reproduce   # 文章冠軍組態的各種讀法
  .venv/bin/python tools/invsqrt_poly/model/poly_model.py scan        # 掃鄰近組態
  .venv/bin/python tools/invsqrt_poly/model/poly_model.py spec        # 產生規格用的係數表與自我檢查
記憶體：每個 x 約十幾個 int64 陣列，單一程序 < 2 GiB。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "out" / "invsqrt_poly" / "model"
HERE = Path(__file__).resolve().parent

N_P = 10
MAX_X = 3 * (2**N_P - 2) ** 2  # 3,133,452
PRECISION_BITS = 24
QMAX = 10  # x < 2^22 → e ≤ 21 → q ≤ 10
MASK64 = (1 << 64) - 1


# ---------------------------------------------------------------- 官方目標值與容許值


def reference():
    """和官方 reference_values 一樣（beta = 1）：target、tol，uint64，單位 2^-64 圈。"""
    cache = OUT / "target.npz"
    if cache.exists():
        d = np.load(cache)
        if len(d["target"]) == MAX_X:
            return d["target"], d["tol"]
    t0 = time.time()
    rs = [math.isqrt((1 << 130) // x) for x in range(1, MAX_X + 1)]
    target = np.array([((r + 1) >> 1) & MASK64 for r in rs], dtype=np.uint64)
    tol = np.array([min(r >> (PRECISION_BITS + 1), 1 << 63) for r in rs], dtype=np.uint64)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, target=target, tol=tol)
    print(f"(目標值算了 {time.time() - t0:.1f} 秒，存到 {cache})", file=sys.stderr)
    return target, tol


# ---------------------------------------------------------------- 組態


@dataclasses.dataclass(frozen=True)
class Config:
    k: int = 7  # 索引用的高小數位數；S = 2^(k+1)
    w0: int = 27  # C0 位數（LSB 2^-w0；最高位 2^-1 恆為 1，所以查表只存 w0−1 位）
    w1: int = 17  # |C1| 位數
    w2: int = 9  # C2 位數
    u1: int | None = None  # 外層乘法用的 |s_u| 位數（預設 20−k，即全部）
    u2: int = 9  # 內層乘法用的 |s_u| 位數
    half1: bool = False  # 外層 |s_u| 後面接常數 1/2 LSB（修正一補數的 −1 LSB）
    half2: bool = False  # 內層同上
    twos: bool = False  # True：用精確的 |tail − half|（二補數取絕對值，要 +1 加法器；文章說它省掉了）
    mul: str = "exact"  # exact：floor(完整乘積)；rows：每列先截斷再相加（電路的截斷三角形）
    g1: int = 1  # 外層乘積的保護位（Y 的 LSB = 2^-(w0+g1)）
    g2: int = 0  # 內層乘積的保護位
    cut: int = 38  # 相位最低位 2^-cut
    share2: int = 1  # 幾個相鄰區間共用一個 C2（同一個 r 內）
    fit: str = "article"  # none / article / article_rel / search
    c1_bias: str = "article"  # |C1| 的偏差修正：article（−C2·b_u2 − lsb1/2）/ none / b（只減 C2·b_u2）/ lsb（只減 lsb1/2）

    @property
    def S(self):
        return 2 ** (self.k + 1)

    @property
    def T(self):
        return 21 - self.k

    @property
    def ua(self):
        return 20 - self.k

    @property
    def U1(self):
        return self.ua if self.u1 is None else self.u1

    @property
    def L0(self):
        return self.w0

    @property
    def L1(self):
        return self.k + 2 + self.w1

    @property
    def L2(self):
        return 2 * self.k + 3 + self.w2

    @property
    def LY(self):
        return self.w0 + self.g1

    @property
    def n_rot(self):
        return self.cut - 3

    def label(self):
        f = self
        s = (f"k={f.k}(S={f.S}) w=({f.w0},{f.w1},{f.w2}) u=({f.U1},{f.u2}) "
             f"half=({int(f.half1)},{int(f.half2)}) mul={f.mul} g=({f.g1},{f.g2}) cut={f.cut}")
        if f.twos:
            s += " |u|精確"
        if f.share2 > 1:
            s += f" C2共用={f.share2}"
        if f.c1_bias != "article":
            s += f" C1修正={f.c1_bias}"
        return s + f" fit={f.fit}"


ARTICLE = Config()  # 文章原文的字面讀法（一補數不補 1/2、乘積取完整 floor）


# ---------------------------------------------------------------- 每個 x 的基本量


class Inputs:
    """所有 x 的正規化結果，依 k 排序成區間連續的片段。"""

    def __init__(self):
        self.target, self.tol = reference()
        x = np.arange(1, MAX_X + 1, dtype=np.int64)
        e = np.zeros_like(x)
        for b in range(1, 22):
            e[x >= (1 << b)] = b
        self.x = x
        self.e = e
        self.q = e >> 1
        self.r = e & 1
        self.M = x << (21 - e)
        assert ((self.M >> 21) == 1).all()
        # 精確目標的正規化值 F = 2^q/√x（float64，只用在 c0 置中的估算；最後的檢查一律用整數 target/tol）
        self.F = np.exp2(self.q.astype(np.float64)) / np.sqrt(x.astype(np.float64))
        self._byk = {}

    def for_k(self, k):
        if k in self._byk:
            return self._byk[k]
        T = 21 - k
        j = (self.M >> T) & ((1 << k) - 1)
        idx = self.r * (1 << k) + j
        order = np.argsort(idx, kind="stable")
        tail = (self.M & ((1 << T) - 1))[order]
        half = 1 << (T - 1)
        neg = tail < half
        a = np.where(neg, half - 1 - tail, tail - half)
        idx_s = idx[order]
        bounds = np.searchsorted(idx_s, np.arange(2 ** (k + 1) + 1))
        a_twos = np.abs(tail - half)
        d = dict(order=order, idx=idx_s, tail=tail, neg=neg, a=a, a_twos=a_twos, q=self.q[order],
                 x=self.x[order], F=self.F[order], target=self.target[order], tol=self.tol[order],
                 bounds=bounds)
        self._byk[k] = d
        return d


# ---------------------------------------------------------------- 乘法語意


def mult(B, LB, A, fA, Lout, mode):
    """B·2^-LB 乘 A·2^-fA（A ≥ 0），結果以 2^-Lout 為單位、往下取整。

    exact：floor(B·A / 2^sh)。
    rows ：對 A 的每個為 1 的位元 i，先把 B·2^i 截到 2^-Lout（floor），再加總。
           這是電路裡「每列只保留輸出 LSB 以上的位元」的截斷乘法。B 可以是負的時候不要用。
    """
    sh = LB + fA - Lout
    if mode == "exact":
        prod = B * A
        return prod >> sh if sh >= 0 else prod << (-sh)
    acc = np.zeros_like(B)
    nbits = int(A.max()).bit_length() if np.size(A) else 0
    for i in range(nbits):
        bit = (A >> i) & 1
        s = sh - i
        row = B >> s if s >= 0 else B << (-s)
        acc += bit * row
    return acc


def mult_rows_widths(wB, LB, fA, nA, Lout):
    """rows 模式下每一列實際保留的位元數（給成本模型）。B 佔 2^-(LB−wB+1) .. 2^-LB。"""
    widths = []
    for i in range(nA):  # A 的位元 i 權重 2^(i − fA)
        top = LB - wB + 1 + (fA - i)  # 該列 MSB 的指數
        bot = LB + (fA - i)  # 該列 LSB 的指數
        keep = min(bot, Lout) - top + 1
        widths.append(max(0, keep))
    return widths


# ---------------------------------------------------------------- 管線


def amag(cfg: Config, d):
    return d["a_twos"] if cfg.twos else d["a"]


def magnitudes(cfg: Config, a):
    """外層與內層乘法用的 |s_u| 整數與小數位數。twos 模式時 a 是 |tail − half|（可到 2^(T−1)）。"""
    A1 = a >> (cfg.ua - cfg.U1)
    f1 = cfg.U1
    if cfg.half1:
        A1 = 2 * A1 + 1
        f1 += 1
    A2 = a >> (cfg.ua - cfg.u2)
    f2 = cfg.u2
    if cfg.half2:
        A2 = 2 * A2 + 1
        f2 += 1
    return A1, f1, A2, f2


def datapath(cfg: Config, c1x, c2x, neg, a):
    """回傳 (T2, S1, P, D)；D = Y − c0·2^g1（以 2^-LY 為單位）。"""
    A1, f1, A2, f2 = magnitudes(cfg, a)
    T2 = mult(c2x, cfg.L2, A2, f2, cfg.L1 + cfg.g2, cfg.mul)
    S1 = (c1x << cfg.g2) + np.where(neg, T2, -T2)
    P = mult(S1, cfg.L1 + cfg.g2, A1, f1, cfg.LY, cfg.mul)
    D = np.where(neg, P, -P)
    return T2, S1, P, D


def phase_error(cfg: Config, Y, q, target):
    """Y（2^-LY 單位）→ 相位 Z·2^-cut → 和官方 target 的有號誤差（2^-64 圈）。"""
    sh = cfg.cut - cfg.LY - q
    Yu = Y.astype(np.int64)
    Z = np.where(sh >= 0, Yu << np.maximum(sh, 0), Yu >> np.maximum(-sh, 0))
    theta = Z.astype(np.uint64) << np.uint64(64 - cfg.cut)
    return (theta - target).view(np.int64)


def evaluate(cfg: Config, inp: Inputs, coef, arrays=False):
    """對全部 x 算誤差。coef = dict(c0, c1, c2) 皆為長度 S 的 int64。

    arrays=True 時另外回傳依 x 排列（x−1 為索引）的 Y、err 陣列。
    """
    d = inp.for_k(cfg.k)
    idx = d["idx"]
    c0x, c1x, c2x = coef["c0"][idx], coef["c1"][idx], coef["c2"][idx]
    T2, S1, P, D = datapath(cfg, c1x, c2x, d["neg"], amag(cfg, d))
    Y = (c0x << cfg.g1) + D
    err = phase_error(cfg, Y, d["q"], d["target"])
    if arrays:
        Yx = np.empty_like(Y)
        Ex = np.empty_like(err)
        Yx[d["order"]] = Y
        Ex[d["order"]] = err
        return Yx, Ex
    used = np.abs(err).astype(np.uint64)
    tol = d["tol"]
    ratio = used / tol.astype(np.float64)
    margin = tol.astype(np.int64) - used.astype(np.int64)
    w = int(np.argmax(ratio))
    res = dict(
        max_ratio=float(ratio.max()),
        max_rel_error=float(ratio.max()) * 2.0**-24,
        worst_x=int(d["x"][w]),
        n_fail=int((used > tol).sum()),
        min_margin_units=int(margin.min()),
        min_margin_turn=float(margin.min()) / 2**64,
        Y_min=int(Y.min()), Y_max=int(Y.max()),
        S1_min=int(S1.min()), S1_max=int(S1.max()),
        T2_max=int(T2.max()), P_max=int(P.max()),
        Y_ge_one_with_shift=int(((Y >= (1 << cfg.LY)) & (d["q"] > 0)).sum()),
        Y_in_half_one=bool((Y >= (1 << (cfg.LY - 1))).all() and (Y < (1 << cfg.LY)).all()),
        Y_ge_one=int((Y >= (1 << cfg.LY)).sum()),
    )
    res.update(rotation_cost(cfg, res["min_margin_units"], Y))
    return res


def rotation_cost(cfg: Config, min_margin_units, Y=None):
    n_rot = cfg.n_rot
    out = dict(n_rot=n_rot)
    if min_margin_units <= 0:
        out.update(eps=None, t_per_rot=None, rot_toffoli=None)
        return out
    eps = math.pi * min_margin_units / 2**64 / n_rot
    tpr = 0.56 * math.log2(1 / eps) + 5.3
    out.update(eps=eps, t_per_rot=tpr, rot_toffoli=n_rot * tpr / 4, t_gate_toffoli=0.25)
    # 永遠是 0 的低位（cut 比 LY+QMAX 還細的那幾位）不需要 rotation
    useful = min(cfg.cut, cfg.LY + QMAX) - 3
    if useful < n_rot:
        eps2 = math.pi * min_margin_units / 2**64 / useful
        tpr2 = 0.56 * math.log2(1 / eps2) + 5.3
        out.update(n_rot_useful=useful, rot_toffoli_useful=useful * tpr2 / 4)
    return out


# ---------------------------------------------------------------- 連續 minimax（Remez，用稠密網格 LP 求）


_FIT_CACHE = {}


def _lp_fit(g, t, fixed_c2=None):
    """在網格 t 上求 p(t) = p0 + p1 t + p2 t^2 的最小最大相對誤差。回傳 (p0, p1, p2, δ)。"""
    from scipy.optimize import linprog

    if fixed_c2 is None:
        V = np.stack([np.ones_like(t), t, t * t], axis=1)
        rhs = g
    else:
        V = np.stack([np.ones_like(t), t], axis=1)
        rhs = g - fixed_c2 * t * t
    n, m = V.shape
    # 先用最小平方法得到 p_ls，再對修正量 Δ 解 LP；全部除以殘差尺度 sc，避免 HiGHS 的 1e-7 容差吃掉 δ。
    p_ls = np.linalg.lstsq(V / g[:, None], rhs / g, rcond=None)[0]
    res0 = V @ p_ls - rhs
    sc = float(np.max(np.abs(res0 / g)))
    # 變數 (Δ..., δ')：|res0/sc + V Δ| ≤ δ' g
    A = np.block([[V, -g[:, None]], [-V, -g[:, None]]])
    b = np.concatenate([-res0 / sc, res0 / sc])
    c = np.zeros(m + 1)
    c[-1] = 1
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * m + [(0, None)], method="highs")
    assert res.status == 0, res.message
    p = p_ls + res.x[:m] * sc
    res.x[-1] *= sc
    if fixed_c2 is None:
        return p[0], p[1], p[2], res.x[-1]
    return p[0], p[1], fixed_c2, res.x[-1]


def continuous_fit(k, center_half, share2=1):
    """每個區間 (r, j) 的連續 minimax 係數。區間的局部座標 t ∈ [−1, 1]，m = m_c + t·2^-(k+1)。

    center_half=True：中點取整數 tail 的真正中點 half − 1/2；False：取 half（文章的 2^13）。
    回傳 dict(C0, C1abs, C2, delta)，皆為長度 S 的 float64。
    """
    key = (k, center_half, share2)
    if key in _FIT_CACHE:
        return _FIT_CACHE[key]
    S = 2 ** (k + 1)
    T = 21 - k
    c = (1 << (T - 1)) - (0.5 if center_half else 0.0)
    h = 2.0 ** -(k + 1)
    N = 601
    t = np.cos(np.pi * np.arange(N) / (N - 1))[::-1].copy()
    C0 = np.zeros(S)
    C1 = np.zeros(S)
    C2 = np.zeros(S)
    dl = np.zeros(S)
    gs = []
    for idx in range(S):
        r, j = divmod(idx, 2**k)
        mc = 1 + j * 2.0**-k + c * 2.0**-21
        g = 2.0 ** (-r / 2) / np.sqrt(mc + t * h)
        gs.append(g)
        C0[idx], C1[idx], C2[idx], dl[idx] = _lp_fit(g, t)
    if share2 > 1:
        for idx0 in range(0, S, share2):
            c2s = float(np.mean(C2[idx0 : idx0 + share2]))
            for idx in range(idx0, idx0 + share2):
                C0[idx], C1[idx], C2[idx], dl[idx] = _lp_fit(gs[idx], t, fixed_c2=c2s)
    out = dict(C0=C0, C1abs=-C1, C2=C2, delta=dl)
    _FIT_CACHE[key] = out
    return out


# ---------------------------------------------------------------- 定點係數


def _seg(d, idx):
    lo, hi = d["bounds"][idx], d["bounds"][idx + 1]
    return lo, hi


def _best_c0(cfg, Dseg, qseg, tgt, tol, c0_guess):
    """在 c0_guess 附近找讓這個區間 max |error|/tol 最小的 c0（精確的官方誤差）。"""
    tolf = tol.astype(np.float64)

    lim_hi = 1 << cfg.LY
    lim_lo = 1 << (cfg.LY - 1)

    def score(c0):
        Y = (np.int64(c0) << cfg.g1) + Dseg
        err = phase_error(cfg, Y, qseg, tgt)
        sc = float((np.abs(err) / tolf).max())
        # Y 必須留在 [1/2, 1)：最高位恆為 1（不用 qubit）、也不會進位到整數位
        if Y.max() >= lim_hi or Y.min() < lim_lo:
            sc += 1000.0
        return sc

    best = (score(c0_guess), c0_guess)
    # 往下坡走（凸或近似凸）
    for step in (1, -1):
        c = c0_guess + step
        s = score(c)
        while s < best[0]:
            best = (s, c)
            c += step
            s = score(c)
    return best[1], best[0]


def fit_coeffs(cfg: Config, inp: Inputs, verbose=False):
    """依 cfg.fit 產生定點係數。回傳 dict(c0, c1, c2)（int64，長度 S）與擬合資訊。"""
    d = inp.for_k(cfg.k)
    center_half = cfg.half1
    cf = continuous_fit(cfg.k, center_half, cfg.share2)
    S = cfg.S
    c2 = np.round(cf["C2"] * 2.0**cfg.L2).astype(np.int64)
    # 文章：|C1|_eff = |C1| − C2·b_u2 − lsb1/2，b_u2 = 2^-u2 / 2
    b_u2 = 0.0 if cfg.half2 else 0.5 * 2.0**-cfg.u2
    mode = "none" if cfg.fit == "none" else cfg.c1_bias
    tb = cf["C2"] * b_u2 if mode in ("article", "b") else 0.0
    tl = 0.5 if mode in ("article", "lsb") else 0.0
    c1 = np.round((cf["C1abs"] - tb) * 2.0**cfg.L1 - tl).astype(np.int64)
    c0 = np.round(cf["C0"] * 2.0**cfg.L0).astype(np.int64)
    info = dict(continuous_max_rel=float(cf["delta"].max()))
    if cfg.fit == "none":
        return dict(c0=c0, c1=c1, c2=c2), info

    neg, a, q = d["neg"], amag(cfg, d), d["q"]
    idx = d["idx"]
    T2, S1, P, D = datapath(cfg, c1[idx], c2[idx], neg, a)
    # 文章的 C0 置中：R = F·2^LY − D，c0 = round_lsb0((min R + max R)/2 + 2^(10−cut)/4)
    R = d["F"] * 2.0**cfg.LY - D
    bnd = d["bounds"]
    nonempty = bnd[1:] > bnd[:-1]
    starts = bnd[:-1][nonempty]
    Rmin = np.minimum.reduceat(R, starts)
    Rmax = np.maximum.reduceat(R, starts)
    bias = 0.25 * 2.0 ** (QMAX - cfg.cut) * 2.0**cfg.LY
    c0n = np.round(((Rmin + Rmax) / 2 + bias) / 2.0**cfg.g1).astype(np.int64)
    c0 = c0.copy()
    c0[np.flatnonzero(nonempty)] = c0n
    info["empty_intervals"] = int((~nonempty).sum())
    if cfg.fit == "article":
        return dict(c0=c0, c1=c1, c2=c2), info

    # article_rel：c0 改成對官方誤差做精確的 minimax；search：另外在 c1、c2 附近搜尋
    tgt, tol = d["target"], d["tol"]
    c0b = c0.copy()
    c1b = c1.copy()
    c2b = c2.copy()
    if cfg.fit == "article_rel":
        for i in np.flatnonzero(nonempty):
            lo, hi = _seg(d, i)
            c0b[i], _ = _best_c0(cfg, D[lo:hi], q[lo:hi], tgt[lo:hi], tol[lo:hi], int(c0[i]))
        return dict(c0=c0b, c1=c1b, c2=c2b), info

    if cfg.fit != "search":
        raise ValueError(cfg.fit)
    # search：每組（共用 C2 的區間）在 c2 ± R2 內試，每個區間在 c1 ± R1 內試，c0 精確 minimax
    R1, R2 = 3, 2
    grp = cfg.share2
    for g0 in range(0, S, grp):
        members = [i for i in range(g0, g0 + grp) if nonempty[i]]
        if not members:
            continue
        best_g = None
        for dc2 in range(-R2, R2 + 1):
            c2v = int(c2[g0]) + dc2
            if c2v < 0:
                continue
            tot = 0.0
            picks = []
            for i in members:
                lo, hi = _seg(d, i)
                negs, as_, qs = neg[lo:hi], a[lo:hi], q[lo:hi]
                best_i = None
                for dc1 in range(-R1, R1 + 1):
                    c1v = int(c1[i]) + dc1
                    _, _, _, Ds = datapath(cfg, np.full(hi - lo, c1v), np.full(hi - lo, c2v), negs, as_)
                    Rs = d["F"][lo:hi] * 2.0**cfg.LY - Ds
                    g = int(round(((Rs.min() + Rs.max()) / 2) / 2.0**cfg.g1))
                    c0v, sc = _best_c0(cfg, Ds, qs, tgt[lo:hi], tol[lo:hi], g)
                    if best_i is None or sc < best_i[0]:
                        best_i = (sc, c0v, c1v)
                picks.append((i, best_i))
                tot = max(tot, best_i[0])
            if best_g is None or tot < best_g[0]:
                best_g = (tot, c2v, picks)
        _, c2v, picks = best_g
        for i, (sc, c0v, c1v) in picks:
            c2b[i] = c2v
            c1b[i] = c1v
            c0b[i] = c0v
        for i in range(g0, g0 + grp):
            c2b[i] = c2v
        if verbose and g0 % 32 == 0:
            print(f"  search 區間 {g0}/{S}", file=sys.stderr)
    return dict(c0=c0b, c1=c1b, c2=c2b), info


# ---------------------------------------------------------------- 單一 x 的參考實作（給電路逐步對照）


def trace(cfg: Config, coef, x: int):
    """給定 x，回傳每一步的中間值（全部是 Python 整數）。和 evaluate 的向量版逐位相同。"""
    assert 1 <= x <= MAX_X
    e = x.bit_length() - 1
    M = x << (21 - e)
    q, r = e >> 1, e & 1
    T = cfg.T
    j = (M >> T) & ((1 << cfg.k) - 1)
    idx = r * (1 << cfg.k) + j
    tail = M & ((1 << T) - 1)
    half = 1 << (T - 1)
    s = int(tail < half)
    a = (half - 1 - tail) if s else (tail - half)
    if cfg.twos:
        a = abs(tail - half)
    c0, c1, c2 = int(coef["c0"][idx]), int(coef["c1"][idx]), int(coef["c2"][idx])
    A1, f1, A2, f2 = magnitudes(cfg, np.array([a], dtype=np.int64))
    A1, A2 = int(A1[0]), int(A2[0])

    def mul1(B, LB, A, fA, Lout):
        sh = LB + fA - Lout
        if cfg.mul == "exact":
            p = B * A
            return p >> sh if sh >= 0 else p << -sh
        acc = 0
        for i in range(A.bit_length()):
            if (A >> i) & 1:
                ss = sh - i
                acc += B >> ss if ss >= 0 else B << -ss
        return acc

    T2 = mul1(c2, cfg.L2, A2, f2, cfg.L1 + cfg.g2)
    S1 = (c1 << cfg.g2) + (T2 if s else -T2)
    P = mul1(S1, cfg.L1 + cfg.g2, A1, f1, cfg.LY)
    Y = (c0 << cfg.g1) + (P if s else -P)
    sh = cfg.cut - cfg.LY - q
    Z = Y << sh if sh >= 0 else Y >> -sh
    theta = (Z << (64 - cfg.cut)) & MASK64
    rr = math.isqrt((1 << 130) // x)
    target = ((rr + 1) >> 1) & MASK64
    tol = min(rr >> 25, 1 << 63)
    err = (theta - target) & MASK64
    if err >= 1 << 63:
        err -= 1 << 64
    return dict(x=x, e=e, q=q, r=r, M=M, j=j, idx=idx, tail=tail, s=s, a=a,
                c0=c0, c1=c1, c2=c2, A2=A2, f2=f2, A1=A1, f1=f1, T2=T2, S1=S1, P=P, Y=Y,
                shift=sh, Z=Z, phase_turns=Z / 2**cfg.cut, theta=theta, target=target, tol=tol,
                error=err, ok=abs(err) <= tol)


# ---------------------------------------------------------------- 成本模型（估計）


NORM_FWD = 100  # 文章：單導一正規化正向約 100 Toffoli（假設，未實測）
NORM_REV = 100


def qrom_hmr(S):
    return min(math.ceil(S / lam) + lam - 2 for lam in range(1, S + 1))


def adder_toffoli(n, e):
    """kickmix iadd 實測規律：n 位元加法、借 e 個 qubit → 2n − 3 − min(e, n−2) 個 Toffoli（n ≥ 2）。"""
    if n <= 1:
        return 0
    return 2 * n - 3 - min(max(e, 0), n - 2)


def _rows(cfg, res):
    """內外層乘法每列保留的位元數。exact 模式要算完整乘積（所有列都是全寬）。"""
    A1n = cfg.U1 + (1 if cfg.half1 else 0)
    A2n = cfg.u2 + (1 if cfg.half2 else 0)
    wS1 = max(int(res["S1_max"]).bit_length(), cfg.w1 + cfg.g2)
    wc2 = max(int(res.get("c2_max", 0)).bit_length(), 1)
    if cfg.mul == "exact":
        inner = [wc2] * A2n
        outer = [wS1] * A1n
        low_in = cfg.L2 + A2n - (cfg.L1 + cfg.g2)
        low_out = cfg.L1 + cfg.g2 + A1n - cfg.LY
    else:
        inner = mult_rows_widths(wc2, cfg.L2, A2n, A2n, cfg.L1 + cfg.g2)
        outer = mult_rows_widths(wS1, cfg.L1 + cfg.g2, A1n, A1n, cfg.LY)
        low_in = low_out = 0
    return inner, outer, max(low_in, 0), max(low_out, 0), wS1, wc2


def cost_model(cfg: Config, res, smax=18):
    """兩個簡單成本模型（全部是估計，沒有蓋電路）。

    article：照文章 5.2 節的記帳方式，用來和文章的 97 qubit / 1,691 Toffoli 對照——
      Q = 22 (x) + 5 (q,r) + (w0−1) + w1 + w2 (查表輸出) + smax（加法器進位預算）
      每列 = n 個 AND + 加法 n−1（2n−1 ≤ smax 時）否則 2n；乘積直接加進目標暫存器，不另外算進位傳遞
      雙向 = 正規化 100+100 + QROM (S−1) + HMR + 2×(兩個乘法 + 4 級右移)
    real：把文章省略的東西補上（仍是估計）——
      暫存器：x 22、q/r 5、Y (LY−1，最高位恆為 1 不用存)、右移空間 QMAX、S1、c2、T2 累加器、P 累加器、
              exact 模式要多留完整乘積的低位、加法器借用的 B 個 qubit
      每列 = n 個 AND + kickmix 實測加法 2m−3−min(e, m−2)（m = n+1，e = B − n）
      另外：T2 加進 S1、P 加進 Y 各一次加法；4 級右移每級 LY−1 個 CSWAP；正反各一次
      B 在 2..45 之間取 Q×C 最小者
    """
    inner, outer, low_in, low_out, wS1, wc2 = _rows(cfg, res)
    rot = res.get("rot_toffoli")
    rot = float("nan") if rot is None else rot + 0.25

    def rowcost_a(n):
        if n <= 0:
            return 0
        return 2 * n - 1 if 2 * n - 1 <= smax else 2 * n

    # 文章的記帳一律用截斷三角形的列寬（即使誤差模型是 exact）
    A1n = cfg.U1 + (1 if cfg.half1 else 0)
    A2n = cfg.u2 + (1 if cfg.half2 else 0)
    inner_t = mult_rows_widths(wc2, cfg.L2, A2n, A2n, cfg.L1 + cfg.g2)
    outer_t = mult_rows_widths(wS1, cfg.L1 + cfg.g2, A1n, A1n, cfg.LY)
    mul_a = sum(rowcost_a(n) for n in inner_t) + sum(rowcost_a(n) for n in outer_t)
    shift_a = 4 * cfg.LY
    qrom_f = cfg.S - 1
    qrom_r = qrom_hmr(cfg.S)
    tof_a = NORM_FWD + NORM_REV + qrom_f + qrom_r + 2 * (mul_a + shift_a)
    Q_a = 22 + 5 + (cfg.w0 - 1) + cfg.w1 + cfg.w2 + smax
    C_a = tof_a + rot

    accT2 = int(res["T2_max"]).bit_length() + low_in
    accP = int(res["P_max"]).bit_length() + low_out
    base_q = 22 + 5 + (cfg.LY - 1) + QMAX + wS1 + wc2 + accT2 + accP
    best = None
    for B in range(2, 46):
        f = NORM_FWD + (cfg.S - 2)
        for n in inner + outer:
            if n > 0:
                f += n + adder_toffoli(n + 1, B - n)
        f += adder_toffoli(wS1, B) + adder_toffoli(cfg.LY - 1, B)
        f += 4 * (cfg.LY - 1)
        rev = f - NORM_FWD - (cfg.S - 2) + NORM_REV + qrom_r
        tof = f + rev
        Q = base_q + B
        C = tof + rot
        if best is None or Q * C < best["score"]:
            best = dict(Q=Q, toffoli=tof, B=B, C=C, score=Q * C)
    # real_inplace：不設累加器，每列直接加進 S1／Y（進位要一路傳到暫存器頂端）
    base_q2 = 22 + 5 + (cfg.LY - 1) + QMAX + wS1 + wc2 + low_in + low_out
    best2 = None
    for B in range(2, 46):
        f = NORM_FWD + (cfg.S - 2)
        for n in inner:
            if n > 0:
                f += n + adder_toffoli(wS1, B - n)
        for n in outer:
            if n > 0:
                f += n + adder_toffoli(cfg.LY - 1, B - n)
        f += 4 * (cfg.LY - 1)
        rev = f - NORM_FWD - (cfg.S - 2) + NORM_REV + qrom_r
        tof = f + rev
        Q = base_q2 + B
        C = tof + rot
        if best2 is None or Q * C < best2["score"]:
            best2 = dict(Q=Q, toffoli=tof, B=B, C=C, score=Q * C)
    return dict(article=dict(Q=Q_a, toffoli=tof_a, mul_fwd=mul_a, C=C_a, score=Q_a * C_a),
                real=best, real_inplace=best2, inner_rows=inner, outer_rows=outer, accT2=accT2, accP=accP,
                qrom_fwd=qrom_f, qrom_hmr=qrom_r, rot_toffoli=rot)


# ---------------------------------------------------------------- 指令


def run_one(cfg: Config, inp: Inputs, verbose=False):
    t0 = time.time()
    coef, info = fit_coeffs(cfg, inp, verbose=verbose)
    res = evaluate(cfg, inp, coef)
    res.update(info)
    res["c0_top_bit_always_1"] = bool((coef["c0"] >= (1 << (cfg.L0 - 1))).all())
    res["c0_max"] = int(coef["c0"].max())
    res["c1_bits"] = int(coef["c1"].max()).bit_length()
    res["c2_bits"] = int(coef["c2"].max()).bit_length()
    res["S1_bits"] = int(res["S1_max"]).bit_length()
    res["min_S1_positive"] = res["S1_min"] > 0
    res["seconds"] = round(time.time() - t0, 1)
    res["c2_max"] = int(coef["c2"].max())
    res["cost"] = cost_model(cfg, res)
    return coef, res


def fmt(res):
    c = res["cost"]
    s = (f"max|err|/tol={res['max_ratio']:.4f} (相對誤差 {res['max_rel_error']:.3e}, 最壞 x={res['worst_x']}) "
         f"失敗 {res['n_fail']} 個")
    if res["min_margin_units"] > 0:
        a, r = c["article"], c["real"]
        s += (f"\n    min_margin={res['min_margin_turn']:.3e} 圈  n_rot={res['n_rot']}  "
              f"rotation≈{res['rot_toffoli']:.1f} Toffoli-eq\n    估計（文章記帳）Q={a['Q']} Toffoli={a['toffoli']} "
              f"C={a['C']:.1f} Q×C={a['score']:.0f}；估計（補齊記帳）Q={r['Q']} Toffoli={r['toffoli']} "
              f"C={r['C']:.1f} Q×C={r['score']:.0f}（借 {r['B']} 個 qubit 給加法器）；"
              f"估計（補齊、原位累加）Q={c['real_inplace']['Q']} Toffoli={c['real_inplace']['toffoli']} "
              f"Q×C={c['real_inplace']['score']:.0f}")
    return s


def cmd_reproduce(args):
    inp = Inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    variants = [
        ("文章字面：一補數、完整 floor 乘積、不做偏差吸收", dataclasses.replace(ARTICLE, fit="none")),
        ("文章字面：一補數、完整 floor 乘積、做偏差吸收＋C0 置中", ARTICLE),
        ("補 1/2 LSB（外層）、完整 floor、不吸收", dataclasses.replace(ARTICLE, half1=True, fit="none")),
        ("補 1/2 LSB（外層）、完整 floor、吸收＋置中", dataclasses.replace(ARTICLE, half1=True)),
        ("補 1/2 LSB（外層）、截斷列乘法、不吸收", dataclasses.replace(ARTICLE, half1=True, mul="rows", fit="none")),
        ("補 1/2 LSB（外層）、截斷列乘法、吸收＋置中", dataclasses.replace(ARTICLE, half1=True, mul="rows")),
        ("補 1/2 LSB（內外層）、截斷列乘法、吸收＋置中", dataclasses.replace(ARTICLE, half1=True, half2=True, mul="rows")),
        ("一補數、截斷列乘法、吸收＋置中", dataclasses.replace(ARTICLE, mul="rows")),
        ("補 1/2（外層）、截斷列、精確 minimax 置中", dataclasses.replace(ARTICLE, half1=True, mul="rows", fit="article_rel")),
        ("一補數、完整 floor、精確 minimax 置中", dataclasses.replace(ARTICLE, fit="article_rel")),
        ("二補數絕對值（精確 |u|）、完整 floor、不吸收", dataclasses.replace(ARTICLE, twos=True, fit="none")),
        ("二補數絕對值（精確 |u|）、完整 floor、吸收＋置中", dataclasses.replace(ARTICLE, twos=True)),
        ("二補數絕對值、完整 floor、不做 C1 修正、只做 C0 置中", dataclasses.replace(ARTICLE, twos=True, c1_bias="none")),
        ("補 1/2（外層）、完整 floor、不做 C1 修正、只做 C0 置中", dataclasses.replace(ARTICLE, half1=True, c1_bias="none")),
        ("補 1/2（外層）、完整 floor、內層保護位 g2=1", dataclasses.replace(ARTICLE, half1=True, g2=1)),
        ("補 1/2（外層）、截斷列、外層保護位 g1=3", dataclasses.replace(ARTICLE, half1=True, mul="rows", g1=3)),
        ("補 1/2（外層）、截斷列、g1=3、g2=1", dataclasses.replace(ARTICLE, half1=True, mul="rows", g1=3, g2=1)),
    ]
    if args.search:
        variants += [
            ("二補數絕對值、完整 floor、c1/c2 搜尋", dataclasses.replace(ARTICLE, twos=True, fit="search")),
            ("補 1/2（外層）、完整 floor、c1/c2 搜尋", dataclasses.replace(ARTICLE, half1=True, fit="search")),
            ("補 1/2（外層）、截斷列、c1/c2 搜尋", dataclasses.replace(ARTICLE, half1=True, mul="rows", fit="search")),
        ]
    for name, cfg in variants:
        coef, res = run_one(cfg, inp)
        print(f"[{name}]\n  {cfg.label()}\n  {fmt(res)}\n  連續 minimax 最大相對誤差 {res['continuous_max_rel']:.3e}；"
              f"Y 範圍 [{res['Y_min']}, {res['Y_max']}]（2^LY={1 << cfg.LY}），S1 ∈ [{res['S1_min']}, {res['S1_max']}]，"
              f"c0 最高位恆為 1：{res['c0_top_bit_always_1']}，花 {res['seconds']} 秒", flush=True)
        rows.append(dict(name=name, config=dataclasses.asdict(cfg), result=res))
    path = OUT / "reproduce.json"
    path.write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=str))
    print(f"寫到 {path}")


def base_for_k(k):
    """各 k 的基準位寬：讓 L0=27、L1=26、L2=26（和 k=7 的 (27,17,9)、u2=9 同樣的 LSB）。"""
    return dict(w0=27, w1=24 - k, w2=23 - 2 * k, u2=23 - 2 * k)


FAMILIES = {
    # 名稱: (half1, twos, mul, g1, g2)
    "exact_half": (True, False, "exact", 1, 0),  # 最接近文章數字的讀法（乘積取完整 floor）
    "exact_twos": (False, True, "exact", 1, 0),
    "rows_g1g2": (True, False, "rows", 1, 2),  # 電路寫法：截斷列乘法，內層 2 個保護位
    "rows_g2g2": (True, False, "rows", 2, 2),
}

_SCAN_INP = None


def _scan_worker(cfg_dict):
    """先跑 cut = LY + QMAX；通過的話再一位一位降 cut，直到失敗或降了 4 位。"""
    out = []
    cfg0 = Config(**cfg_dict)
    for dcut in range(0, -5, -1):
        cfg = dataclasses.replace(cfg0, cut=cfg0.cut + dcut)
        try:
            coef, res = run_one(cfg, _SCAN_INP)
        except Exception as ex:  # 記下來，不要讓整個掃描停掉
            out.append(dict(config=dataclasses.asdict(cfg), error=repr(ex)))
            break
        out.append(dict(config=dataclasses.asdict(cfg), result=res))
        if res["n_fail"] > 0:
            break
    return out


def scan_configs(args):
    cfgs = []
    for fam in args.families.split(","):
        half1, twos, mul, g1, g2 = FAMILIES[fam]
        for k in [int(v) for v in args.ks.split(",")]:
            b = base_for_k(k)
            for dw0 in (0, -1):
                for dw1 in (1, 0, -1, -2):
                    for dw2 in (1, 0, -1, -2):
                        for du1 in (0, -1):
                            for du2 in (0, -1, -2):
                                for share in [int(v) for v in args.shares.split(",")]:
                                    w0 = b["w0"] + dw0
                                    cfgs.append(Config(
                                        k=k, w0=w0, w1=b["w1"] + dw1, w2=b["w2"] + dw2,
                                        u1=20 - k + du1, u2=b["u2"] + du2, half1=half1, twos=twos,
                                        mul=mul, g1=g1, g2=g2, cut=w0 + g1 + QMAX,
                                        share2=share, fit=args.fit, c1_bias="none"))
    return cfgs


def cmd_scan(args):
    global _SCAN_INP
    import multiprocessing as mp

    inp = Inputs()
    for k in (6, 7, 8):
        inp.for_k(k)
    for k in (6, 7, 8):
        for ch in (False, True):
            for sh in (1, 2, 4):
                continuous_fit(k, ch, sh)
    _SCAN_INP = inp
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"scan_{args.tag}.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            try:
                done.add(json.dumps(json.loads(line)["config"], sort_keys=True))
            except json.JSONDecodeError:
                pass
    todo = [dataclasses.asdict(c) for c in scan_configs(args)]
    todo = [c for c in todo if json.dumps(c, sort_keys=True) not in done]
    print(f"{len(todo)} 個組態要跑（已做 {len(done)}），{args.workers} 個程序", file=sys.stderr, flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool, out_path.open("a") as fh:
        for n, rows in enumerate(pool.imap_unordered(_scan_worker, todo, chunksize=2)):
            for row in rows:
                fh.write(json.dumps(row, default=str) + "\n")
            if n % 200 == 0:
                fh.flush()
                print(f"  {n}/{len(todo)}  {time.time() - t0:.0f} 秒", file=sys.stderr, flush=True)
    print(f"寫到 {out_path}")


SPEC_CONFIGS = {
    # 文章寬度 (27,17,9)、u=(13,9)、cut=38；補上外層 1/2 LSB；乘積取完整 floor；c1/c2/c0 逐區間搜尋
    "A_article_widths_exact": Config(half1=True, mul="exact", fit="search", c1_bias="none"),
    # 同樣寬度，但乘法是電路好蓋的「截斷列」語意，外層 1 個、內層 2 個保護位（Y 的 LSB 2^-28，cut=38）
    "B_article_widths_rows": Config(half1=True, mul="rows", g1=1, g2=2, fit="search", c1_bias="none"),
    # 掃描中「補齊記帳（分開的累加器）」估計 Q×C 最小的點（S=512）
    "C_min_score_S512": Config(k=8, w0=27, w1=16, w2=6, u1=12, u2=5, half1=True, mul="rows", g1=1, g2=2,
                               cut=37, fit="search", c1_bias="none"),
    # 掃描中「補齊記帳、原位累加」估計 qubit 最少的點（S=512）
    "D_min_qubits_S512": Config(k=8, w0=27, w1=15, w2=5, u1=12, u2=5, half1=True, mul="rows", g1=2, g2=2,
                                cut=39, fit="search", c1_bias="none"),
}


def cmd_spec(args):
    inp = Inputs()
    names = args.names.split(",") if args.names else list(SPEC_CONFIGS)
    for name in names:
        cfg = SPEC_CONFIGS[name] if name in SPEC_CONFIGS else Config(**json.loads(args.config))
        coef, res = run_one(cfg, inp)
        print(f"[{name}] {cfg.label()}\n  {fmt(res)}", flush=True)
        outdir = HERE / "spec" / name
        outdir.mkdir(parents=True, exist_ok=True)
        np.savez(outdir / "coeffs.npz", c0=coef["c0"], c1=coef["c1"], c2=coef["c2"])
        table = [dict(idx=i, r=i >> cfg.k, j=i & ((1 << cfg.k) - 1), c0=int(coef["c0"][i]),
                      c0_stored=int(coef["c0"][i]) - (1 << (cfg.L0 - 1)), c1=int(coef["c1"][i]),
                      c2=int(coef["c2"][i])) for i in range(cfg.S)]
        cfg_d = dataclasses.asdict(cfg)
        cfg_d.update(S=cfg.S, T=cfg.T, L0=cfg.L0, L1=cfg.L1, L2=cfg.L2, LY=cfg.LY, n_rot=cfg.n_rot,
                     U1=cfg.U1)
        (outdir / "coeffs.json").write_text(json.dumps(dict(config=cfg_d, table=table), indent=0))
        res_s = {k: v for k, v in res.items() if k != "cost"}
        res_s["cost_estimate"] = res["cost"]
        (outdir / "result.json").write_text(json.dumps(dict(config=cfg_d, result=res_s), indent=1, default=str))
        # 自我檢查：單一 x 參考實作 vs 向量版（全部 x 的誤差陣列）
        Yx, Ex = evaluate(cfg, inp, coef, arrays=True)
        rng = np.random.default_rng(12345)
        xs = sorted(set([1, 2, 3, 4, 5, 7, 8, 15, 16, 255, 256, 16383, 16384, 16385, 2**20, 2**21 - 1, 2**21,
                         2**21 + 1, MAX_X - 1, MAX_X, res["worst_x"]]
                        + [int(v) for v in rng.integers(1, MAX_X + 1, size=args.n_check)]))
        mism = 0
        vecs = []
        for x in xs:
            t = trace(cfg, coef, x)
            if t["Y"] != int(Yx[x - 1]) or t["error"] != int(Ex[x - 1]):
                mism += 1
            vecs.append(t)
        (outdir / "vectors.json").write_text(json.dumps(vecs[:400], default=str, indent=0))
        print(f"  參考實作 vs 向量版：檢查 {len(xs)} 個 x，不一致 {mism} 個；寫到 {outdir}")


def cmd_refine(args):
    """把 center 掃描裡 base cut（cut = LY + QMAX）的 ratio < 門檻的組態，改用 search 擬合再跑一次（含 cut 往下降）。"""
    global _SCAN_INP
    import multiprocessing as mp

    src = OUT / f"scan_{args.src}.jsonl"
    cand = []
    for line in src.read_text().splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        c = d["config"]
        if "result" not in d or c["cut"] != c["w0"] + c["g1"] + QMAX:
            continue
        if d["result"]["max_ratio"] < args.max_ratio:
            c = dict(c, fit="search")
            cand.append(c)
    inp = Inputs()
    for k in (6, 7, 8):
        inp.for_k(k)
    for k in (6, 7, 8):
        for ch in (False, True):
            for sh in (1, 2, 4):
                continuous_fit(k, ch, sh)
    _SCAN_INP = inp
    out_path = OUT / f"scan_{args.tag}.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            try:
                done.add(json.dumps(json.loads(line)["config"], sort_keys=True))
            except json.JSONDecodeError:
                pass
    todo = [c for c in cand if json.dumps(c, sort_keys=True) not in done]
    print(f"{len(cand)} 個候選，{len(todo)} 個要跑", file=sys.stderr, flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool, out_path.open("a") as fh:
        for n, rows in enumerate(pool.imap_unordered(_scan_worker, todo, chunksize=1)):
            for row in rows:
                fh.write(json.dumps(row, default=str) + "\n")
            fh.flush()
            if n % 50 == 0:
                print(f"  {n}/{len(todo)}  {time.time() - t0:.0f} 秒", file=sys.stderr, flush=True)
    print(f"寫到 {out_path}")


def cmd_trace(args):
    inp = Inputs()
    cfg = Config(**json.loads(args.config)) if args.config else ARTICLE
    coef, res = run_one(cfg, inp)
    print(cfg.label(), fmt(res))
    for x in args.x:
        print(json.dumps(trace(cfg, coef, x), default=str))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("reproduce")
    p.add_argument("--search", action="store_true")
    p.set_defaults(fn=cmd_reproduce)
    p = sub.add_parser("scan")
    p.add_argument("--tag", default="main")
    p.add_argument("--ks", default="6,7,8")
    p.add_argument("--families", default="exact_half,rows_g1g2", help=",".join(FAMILIES))
    p.add_argument("--shares", default="1,2,4")
    p.add_argument("--fit", default="search")
    p.add_argument("--workers", type=int, default=14)
    p.set_defaults(fn=cmd_scan)
    p = sub.add_parser("refine")
    p.add_argument("--src", default="center")
    p.add_argument("--tag", default="refine")
    p.add_argument("--max-ratio", type=float, default=1.6)
    p.add_argument("--workers", type=int, default=16)
    p.set_defaults(fn=cmd_refine)
    p = sub.add_parser("spec")
    p.add_argument("--names", default=None, help=",".join(SPEC_CONFIGS))
    p.add_argument("--config", default=None)
    p.add_argument("--n-check", type=int, default=3000)
    p.set_defaults(fn=cmd_spec)
    p = sub.add_parser("trace")
    p.add_argument("--config", default=None, help="Config 的 JSON")
    p.add_argument("x", type=int, nargs="+")
    p.set_defaults(fn=cmd_trace)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
