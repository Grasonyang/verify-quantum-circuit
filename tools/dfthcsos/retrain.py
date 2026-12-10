"""量化感知重訓（issue #10）：在更便宜的形狀上連 angle word 一起重訓，看 error_2 能不能回到 0.020 以下。

兩步（都只看 error_2，它是 #9 找到的瓶頸；error_1、E_gap 要等 error_2 過了才值得 refit）：

  continuous：二體角度（連續、不量化）與 w 一起用 L-BFGS-B 最佳化 error_2^2。
              角度做對角前置調整：每個角度除以它旋轉時 parent 的振幅（振幅小的角度幾乎不影響向量，
              允許它走大步），再整體乘一個比例讓角度與 w 的梯度同量級。沒有這個調整時角度幾乎不動。
  anneal：    從連續解出發，目標加上 mu * sum_k g_k sin^2(pi theta_k)（g_k = 振幅^2 * 向量權重^2），
              mu 每階段加倍，把角度一起拉到整數格點；最後四捨五入、重擬 w。

用法：
    .venv/bin/python tools/dfthcsos/retrain.py continuous --C 40 --rounds 8 --out c40.npz
    .venv/bin/python tools/dfthcsos/retrain.py continuous --C 40 --start c40.npz --out c40b.npz   # 接著跑
    .venv/bin/python tools/dfthcsos/retrain.py anneal --C 40 --start c40.npz --out a40.npz
    .venv/bin/python tools/dfthcsos/retrain.py anneal --C 45 --brot 6 --start c45.npz --out a45b6.npz
記憶體約 1 GB；單執行緒每次評估約 0.3 秒（T 的特徵分解只留 |lam| > 1e-6，約 1,040 個）。

npz 的內容：theta（二體角度，7 位元 word 單位，連續）、w、h；anneal 的輸出另有 words2（brot 位元的整數 word）。
一體 word 沿用公開的（還沒動）。結果見 README 的「量化感知重訓」。
"""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feasibility  # noqa: E402
import inputs  # noqa: E402
import qat  # noqa: E402

N = inputs.N_ORBITALS
log = feasibility.log


def amplitude(theta, tree, brot):
    """每個角度旋轉時 parent 的振幅 |a|：角度動 d（弧度）時向量移動 |a| * d。"""
    rad = np.pi * theta / (1 << (brot - 1))
    v = np.zeros((theta.shape[0], N))
    v[:, 0] = 1.0
    amp = np.empty_like(theta)
    for k, (p, c) in enumerate(tree):
        a = v[:, p].copy()
        amp[:, k] = np.abs(a)
        v[:, p] = np.cos(rad[:, k]) * a
        v[:, c] = np.sin(rad[:, k]) * a
    return amp


class Trainer:
    """一個形狀的狀態：二體角度 theta（brot 位元 word 單位）、w、h。"""

    def __init__(self, R, B, C, brot=7, start=None, tol=1e-6, init=None, ref=None, target=None):
        """start：接續的 npz；init：直接給 (theta, w, h)（7 位元單位，#44 的 DF 起點）。
        兩個都沒給時從公開分解改形狀（#10）。ref、target 可以傳進來避免重算。"""
        self.R, self.B, self.C, self.brot = R, B, C, brot
        ref = inputs.read_reference() if ref is None else ref
        base = feasibility.load_base()
        self.tree = base[1]
        self.words1 = base[0][:N]  # 一體 word（7 位元，沿用公開的）
        if start is not None:
            with np.load(start) as d:
                theta, w, h = d["theta"], d["w"], d["h"]
        elif init is not None:
            theta, w, h = init
        else:
            words, w, h = feasibility.build_variant(ref, base, R, B, C, 7)
            theta = words[N:].astype(float)
        self.theta = theta * 2.0 ** (brot - 7)  # 換成 brot 位元的單位，向量不變
        self.w, self.h = w, h
        target = qat.Target.from_reference(ref, tol=tol) if target is None else target
        self.model = qat.Model(ref, target, R, B, C)

    def error2(self, theta=None, w=None):
        theta = self.theta if theta is None else theta
        w = self.w if w is None else w
        U = qat.decode(theta, self.tree, self.brot)
        return float(np.sqrt(max(self.model.error2(U, w, need_grad=False)[0], 0.0)))

    def _preconditioner(self, pfloor):
        """角度的對角前置調整：1 / max(振幅, pfloor)，再乘比例讓梯度和 w 同量級。"""
        U = qat.decode(self.theta, self.tree, self.brot)
        _, gU, gw = self.model.error2(U, self.w)
        gth = qat.decode_grad(self.theta, self.tree, self.brot, U, gU)
        pre = 1.0 / np.maximum(amplitude(self.theta, self.tree, self.brot), pfloor)
        return pre * float(np.sqrt(np.mean(gw**2)) / np.sqrt(np.mean((gth * pre) ** 2)))

    def optimize(self, iters, pfloor=0.01, penalty=None):
        """角度 + w 一起跑 L-BFGS-B。penalty = (mu, g) 時加上 mu * sum g sin^2(pi theta)。"""
        pre = self._preconditioner(pfloor)
        th0, shape, nth = self.theta.copy(), self.w.shape, self.theta.size
        tree, brot, model = self.tree, self.brot, self.model

        def fun(x):
            th = th0 + x[:nth].reshape(th0.shape) * pre
            w = x[nth:].reshape(shape)
            U = qat.decode(th, tree, brot)
            value, gU, gw = model.error2(U, w)
            gth = qat.decode_grad(th, tree, brot, U, gU)
            if penalty is not None:
                mu, g = penalty
                s = np.sin(np.pi * th)
                value += mu * np.sum(g * s * s)
                gth += mu * g * np.pi * np.sin(2 * np.pi * th)
            return value, np.concatenate([(gth * pre).ravel(), gw.ravel()])

        x0 = np.concatenate([np.zeros(nth), self.w.ravel()])
        res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=[(None, None)] * nth + [(0, None)] * self.w.size,
                       options={"maxiter": iters, "maxcor": 50, "ftol": 0, "gtol": 1e-14})
        self.theta = th0 + res.x[:nth].reshape(th0.shape) * pre
        self.w = res.x[nth:].reshape(shape)
        return res

    def fit_w(self, theta, iters=1000, w=None):
        """向量固定（theta 已經是整數 word，或連續的起點）時只擬 w。"""
        U = qat.decode(theta, self.tree, self.brot)
        w0 = self.w if w is None else w

        def fun(x):
            value, _, gw = self.model.error2(U, x.reshape(w0.shape))
            return value, gw.ravel()

        res = minimize(fun, w0.ravel(), jac=True, method="L-BFGS-B", bounds=[(0, None)] * w0.size,
                       options={"maxiter": iters, "maxcor": 30, "ftol": 0, "gtol": 1e-14})
        return res.x.reshape(w0.shape), float(np.sqrt(max(res.fun, 0.0)))

    def save(self, path, **extra):
        np.savez(path, theta=self.theta * 2.0 ** (7 - self.brot), w=self.w, h=self.h, brot=self.brot,
                 words1=self.words1, **extra)


def run_continuous(tr, rounds, iters, pfloor, out):
    history = []
    for k in range(rounds):
        res = tr.optimize(iters, pfloor)
        e2 = float(np.sqrt(max(res.fun, 0.0)))
        history.append(e2)
        log(f"   第 {k + 1} 輪：連續 error_2 = {e2:.6f}（{res.nit} 步）")
        if out:
            tr.save(out)
    return {"continuous_e2": history}


def run_anneal(tr, stages, iters, grow, mu0, out):
    mu, history = None, []
    for k in range(stages):
        amp = amplitude(tr.theta, tr.tree, tr.brot)
        g = amp**2 * np.sum(tr.w**2, axis=2).reshape(-1)[:, None]
        if mu is None:
            U = qat.decode(tr.theta, tr.tree, tr.brot)
            e2sq = tr.model.error2(U, tr.w, need_grad=False)[0]
            mu = mu0 * e2sq / float(np.sum(g * np.sin(np.pi * tr.theta) ** 2))
        tr.optimize(iters, pfloor=0.05, penalty=(mu, g))
        dist = np.abs(tr.theta - np.round(tr.theta))
        row = {"mu": mu, "e2_continuous": tr.error2(), "e2_rounded": tr.error2(np.round(tr.theta)),
               "far_fraction": float(np.mean(dist > 0.25))}
        history.append(row)
        log(f"   階段 {k + 1}：mu = {mu:.3e}  連續 {row['e2_continuous']:.6f}  直接捨入 {row['e2_rounded']:.6f}  "
            f"離格點 > 0.25 的比例 {row['far_fraction']:.3f}")
        if out:
            tr.save(out)
        mu *= grow
    words = np.round(tr.theta)
    w, e2 = tr.fit_w(words)
    tr.w = w
    log(f"   四捨五入 + 重擬 w：error_2 = {e2:.6f}")
    if out:
        tr.save(out, words2=np.mod(words, 1 << tr.brot).astype(np.int64))
    return {"anneal": history, "quantized_e2": e2}


def main():
    parser = argparse.ArgumentParser(description="dfthcsos 量化感知重訓（#10）")
    parser.add_argument("mode", choices=["continuous", "anneal"])
    parser.add_argument("--R", type=int, default=9)
    parser.add_argument("--B", type=int, default=127)
    parser.add_argument("--C", type=int, default=45)
    parser.add_argument("--brot", type=int, default=7)
    parser.add_argument("--start", type=Path, help="接續的 npz（theta、w、h）；沒給就從公開分解改形狀")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rounds", type=int, default=8, help="continuous：輪數（每輪重算前置調整）")
    parser.add_argument("--iters", type=int, default=500, help="每輪／每階段的 L-BFGS-B 步數（anneal 用 200 就夠）")
    parser.add_argument("--pfloor", type=float, default=0.01, help="continuous：振幅的下限")
    parser.add_argument("--stages", type=int, default=16, help="anneal：階段數")
    parser.add_argument("--grow", type=float, default=2.0, help="anneal：mu 每階段乘上的倍數")
    parser.add_argument("--mu0", type=float, default=0.1, help="anneal：起始懲罰佔 error_2^2 的比例")
    parser.add_argument("--json", type=Path, help="結果附加到這個 JSON lines 檔")
    args = parser.parse_args()
    t0 = time.time()
    tr = Trainer(args.R, args.B, args.C, args.brot, args.start)
    shape = [args.R, args.B, args.C, args.brot]
    log(f"{args.mode} {tuple(shape)}：起點 error_2 = {tr.error2():.6f}")
    if args.mode == "continuous":
        result = run_continuous(tr, args.rounds, args.iters, args.pfloor, args.out)
    else:
        result = run_anneal(tr, args.stages, args.iters, args.grow, args.mu0, args.out)
    result.update({"mode": args.mode, "shape": shape, "start": str(args.start), "seconds": round(time.time() - t0)})
    if args.json:
        with args.json.open("a") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
