"""GPU 上的投影式 L-BFGS，起始矩陣用 lm.py 的 Kronecker 預條件（「預條件擬牛頓」）。

為什麼有這支：實測（README）LM 在後段比舊工具的 scipy L-BFGS-B 收斂得慢；但 scipy 版每步有約 0.3 秒
花在 CPU（機器忙的時候更久），GPU 幾乎閒著。這裡把整個迭代搬到 GPU：
  - 函數與梯度：直接算殘差 r = Ts - X^T X（fp32，約 5 ms；和 gpu.py 同一個算法），梯度用封閉式；
    每隔一段用 fp64 的展開式複核。
  - L-BFGS 兩段遞迴在 GPU 上做（向量 13.7 萬維，m 組）。
  - 起始矩陣 H0 = gamma * D^-1，D 是 lm.Fitter.make_precond 的 Kronecker 區塊（結構化最小平方給的曲率），
    每 refresh 步重算一次。precond="none" 時 H0 = gamma * I（一般的 L-BFGS，只多一個向量/權重的尺度）。
  - w >= 0：貼在 0 且梯度為正的變數固定；沿投影弧線做 Armijo 回溯。
參數化：u = v / |v|（v 的長度不影響模型），w >= 0。

用法見 fit_pqn.py。
"""

import time

import numpy as np
import torch

import core
from lm import Fitter


class PQN:
    def __init__(self, tg, U, W, device="cuda", m=30, precond="kron", refresh=100, log=core.log):
        self.dev, self.log = device, log
        self.Ts64 = torch.tensor(tg["Ts"], device=device, dtype=torch.float64)
        self.Ts32 = self.Ts64.float()
        self.TT, self.offsym = tg["TT"] - tg["offsym"], tg["offsym"]
        self.sym = {torch.float64: core.Sym(device, torch.float64), torch.float32: core.Sym(device, torch.float32)}
        self.V = torch.tensor(np.asarray(U), device=device, dtype=torch.float64).clone()
        self.W = torch.tensor(np.asarray(W), device=device, dtype=torch.float64).clamp_min(0).clone()
        self.R, self.B, self.C = self.W.shape
        self.m, self.precond, self.refresh = m, precond, refresh
        self.eval_dtype = torch.float32
        # 借用 Fitter 的預條件程式（只用它的 make_precond）
        self.helper = Fitter.__new__(Fitter)
        self.helper.dev, self.helper.R, self.helper.B, self.helper.C = device, self.R, self.B, self.C
        self.helper.precond, self.helper.ridge = "kron", 1e-4
        self.helper.sym = self.sym[torch.float64]
        self.helper.sym_cg = self.sym[torch.float32]
        self.history, self.t0, self.evals = [], time.time(), 0
        self.vscale2 = 1.0
        self.compact = True  # precond="none" 時用緊湊表示式（快）

    def fg(self, V, W, dtype=None):
        """error_2^2 與對 (V, W) 的梯度（fp64 張量）。"""
        dtype = dtype or self.eval_dtype
        s = self.sym[dtype]
        Vd, Wd = V.to(dtype), W.to(dtype)
        n = Vd.norm(dim=-1, keepdim=True)
        U = Vd / n
        P = s.outer(U)
        X = torch.bmm(Wd.transpose(1, 2), P)
        Xf = X.reshape(-1, core.NS)
        if dtype == torch.float32:
            r = self.Ts32 - Xf.T @ Xf
            f = float((r.double() ** 2).sum())
            gX = -4 * (Xf @ r)
        else:
            A = Xf @ self.Ts64
            G = Xf @ Xf.T
            f = float(self.TT - 2 * torch.sum(A * Xf) + torch.sum(G * G))
            gX = -4 * (A - G @ Xf)
        gX = gX.reshape(X.shape)
        gW = torch.bmm(P, gX.transpose(1, 2))
        gP = torch.bmm(Wd, gX) * s.wgt
        gU = torch.zeros_like(U)
        gU.index_add_(2, s.i0, gP * U[..., s.i1])
        gU.index_add_(2, s.i1, gP * U[..., s.i0])
        gV = (gU - (gU * U).sum(dim=-1, keepdim=True) * U) / n
        self.evals += 1
        return f + self.offsym, gV.double(), gW.double()

    def make_H0(self):
        """回傳 apply(qV, qW) -> D^-1 q（fp32 算、fp64 回傳）。同時把 |v| 調回 1（模型不變）。"""
        self.V /= self.V.norm(dim=-1, keepdim=True)
        if self.precond == "none":
            return None
        c = torch.float32
        V, W = self.V.to(c), self.W.to(c)
        P = self.sym[c].outer(V)
        X = torch.bmm(W.transpose(1, 2), P).reshape(-1, core.NS)
        G = X @ X.T
        _, Dinv = self.helper.make_precond(V, W, P, X, G)

        def apply(qV, qW):
            a, b = Dinv(qV.to(c), qW.to(c))
            return a.double(), b.double()

        return apply

    def run(self, iters, ckpt=None, seconds=None, every=100, check=1000, target=None):
        if self.precond == "none" and self.compact:
            return self.run_compact(iters, ckpt, seconds, every, check, target)
        V, W = self.V, self.W
        f, gV, gW = self.fg(V, W)
        mem = []  # (sV, sW, yV, yW, rho)
        gamma, H0, fails = 1.0, None, 0
        last_save = time.time()

        def dot(aV, aW, bV, bW):
            # 回傳 GPU 上的純量張量（不同步）；真的要比較大小時才 float()
            return (aV * bV).sum() + (aW * bW).sum()

        for k in range(1, iters + 1):
            if (k - 1) % self.refresh == 0:
                self.V, self.W = V, W
                H0 = self.make_H0()
                V = self.V
                f, gV, gW = self.fg(V, W)
                if self.precond == "none" and not mem:
                    gamma = 1.0 / max(float(dot(gV, gW, gV, gW)) ** 0.5, 1e-30)
                    # 向量與權重的尺度（同 gpu_train.py 的前置調整）：H0 的向量區塊乘 scale^2
                    self.vscale2 = float((gW * gW).mean() / (gV * gV).mean().clamp_min(1e-300))
            free = (W > 0) | (gW < 0)
            qV, qW = gV.clone(), gW * free
            alphas = []
            for sV, sW, yV, yW, rho in reversed(mem):
                a = rho * dot(sV, sW, qV, qW)
                alphas.append(a)
                qV -= a * yV
                qW -= a * yW
            if H0 is None:
                rV, rW = gamma * self.vscale2 * qV, gamma * qW * free
            else:
                rV, rW = H0(qV, qW * free)
                rV, rW = gamma * rV, gamma * rW * free
            for (sV, sW, yV, yW, rho), a in zip(mem, reversed(alphas)):
                b = rho * dot(yV, yW, rV, rW)
                rV += (a - b) * sV
                rW += (a - b) * sW
            dV, dW = -rV, -rW * free
            if float(dot(gV, gW * free, dV, dW)) >= 0:  # 不是下降方向：丟掉記憶重來
                mem = []
                dV, dW = -gV, -gW * free
                if H0 is not None:
                    dV, dW = H0(dV, dW)
                    dW = dW * free
                else:
                    dV = dV * self.vscale2
            step, ok = 1.0, False
            for _ in range(25):
                V2 = V + step * dV
                W2 = (W + step * dW).clamp_min(0)
                f2, gV2, gW2 = self.fg(V2, W2)
                dec = float(dot(gV, gW, V2 - V, W2 - W))
                if f2 <= f + 1e-4 * dec and f2 < f:
                    ok = True
                    break
                step *= 0.5
            if not ok:
                fails += 1
                if not mem or fails > 3:
                    if self.eval_dtype == torch.float32:  # fp32 的雜訊擋住線搜尋：換成 fp64 繼續
                        self.eval_dtype = torch.float64
                        self.log(f"  步 {k}: 線搜尋失敗，函數改用 fp64")
                        f, gV, gW = self.fg(V, W)
                        mem, fails = [], 0
                        continue
                    self.log(f"  步 {k}: 線搜尋失敗，停")
                    break
                mem = []
                continue
            fails = 0
            sV, sW, yV, yW = V2 - V, W2 - W, gV2 - gV, gW2 - gW
            sy = dot(sV, sW, yV, yW)
            if float(sy) > 1e-10 * float(dot(sV, sW, sV, sW) * dot(yV, yW, yV, yW)) ** 0.5:
                mem.append((sV, sW, yV, yW, 1.0 / sy))
                if len(mem) > self.m:
                    mem.pop(0)
                if H0 is None:
                    gamma = sy / (self.vscale2 * (yV * yV).sum() + (yW * yW).sum())
                else:
                    hV, hW = H0(yV, yW)
                    gamma = sy / dot(yV, yW, hV, hW).clamp_min(1e-300)
            V, W, f, gV, gW = V2, W2, f2, gV2, gW2
            el = time.time() - self.t0
            e2 = max(f, 0) ** 0.5
            self.history.append((el, e2))
            if k % every == 0 or k <= 3:
                extra = ""
                if k % check == 0 and self.eval_dtype == torch.float32:
                    f64 = self.fg(V, W, torch.float64)[0]
                    extra = f"  fp64 複核 {max(f64, 0) ** 0.5:.6f}"
                self.log(f"  步 {k}: error_2 = {e2:.6f}  步長 {step:g}  記憶 {len(mem)}  函數 {self.evals} 次  {el:.0f} 秒{extra}")
                if ckpt is not None and time.time() - last_save > 60:
                    last_save = time.time()
                    self.V, self.W = V, W
                    self.save(ckpt)
            if seconds is not None and el > seconds:
                break
            if target is not None and e2 <= target:
                break
        self.V, self.W = V, W
        if ckpt is not None:
            self.save(ckpt)
        return self.e2_64()

    def run_compact(self, iters, ckpt=None, seconds=None, every=100, check=1000, target=None):
        """一般的 L-BFGS（H0 = gamma * 對角尺度），用緊湊表示式（Byrd-Nocedal-Schnabel）：
            H g = H0 g + S^T p1 + H0 Y^T p2
            p2 = -R^-1 a，p1 = R^-T (D + Y H0 Y^T) R^-1 a - R^-T b，a = S g，b = Y H0 g
        R 是 S Y^T 的上三角、D 是它的對角線。每步只要幾次 (m x n) 的矩陣乘向量，
        小矩陣（m x m）在 CPU 上解。比逐對的兩段遞迴少幾百個 GPU 小運算。
        """
        dev, m = self.dev, self.m
        nV = self.V.numel()
        shapeV, shapeW = self.V.shape, self.W.shape
        self.V /= self.V.norm(dim=-1, keepdim=True)

        def pack(a, b):
            return torch.cat([a.reshape(-1), b.reshape(-1)])

        def fg(x):
            f, gV, gW = self.fg(x[:nV].reshape(shapeV), x[nV:].reshape(shapeW))
            return f, pack(gV, gW)

        x = pack(self.V, self.W)
        n = x.numel()
        isW = torch.zeros(n, dtype=torch.bool, device=dev)
        isW[nV:] = True
        f, g = fg(x)
        vs2 = float((g[nV:] ** 2).mean() / (g[:nV] ** 2).mean().clamp_min(1e-300))  # 同 gpu_train 的前置調整
        d0 = torch.ones(n, device=dev, dtype=torch.float64)
        d0[:nV] = vs2
        S = torch.zeros(m, n, device=dev, dtype=torch.float64)
        Y = torch.zeros(m, n, device=dev, dtype=torch.float64)
        SY, YDY = np.zeros((m, m)), np.zeros((m, m))
        order = []  # 由舊到新，存的是 S、Y 的列號
        gamma = 1.0 / max(float(g.norm()), 1e-30)
        last_save, fails = time.time(), 0
        for k in range(1, iters + 1):
            free = ~isW | (x > 0) | (g < 0)
            q = g * free
            r = gamma * d0 * q
            if order:
                o = np.array(order)
                ab = torch.stack([S @ q, Y @ r]).cpu().numpy()  # 一次同步；不複製 S、Y（沒用到的列係數是 0）
                a, b = ab[0][o], ab[1][o]
                Rm = np.triu(SY[np.ix_(o, o)])
                Dm = np.diag(np.diag(Rm))
                Ria = np.linalg.solve(Rm, a)
                p1 = np.linalg.solve(Rm.T, (Dm + gamma * YDY[np.ix_(o, o)]) @ Ria - b)
                p2 = -Ria
                pf = np.zeros((2, m))
                pf[0, o], pf[1, o] = p1, p2
                pf = torch.tensor(pf, device=dev)
                r = r + pf[0] @ S + gamma * d0 * (pf[1] @ Y)
            d = -r * free
            if float(g @ d) >= 0:
                order, d = [], -gamma * d0 * g * free
            step, ok = 1.0, False
            for _ in range(25):
                x2 = x + step * d
                x2 = torch.where(isW, x2.clamp_min(0), x2)
                f2, g2 = fg(x2)
                if f2 < f and f2 <= f + 1e-4 * float(g @ (x2 - x)):
                    ok = True
                    break
                step *= 0.5
            if not ok:
                fails += 1
                if not order or fails > 3:
                    if self.eval_dtype == torch.float32:
                        self.eval_dtype = torch.float64
                        self.log(f"  步 {k}: 線搜尋失敗，函數改用 fp64")
                        f, g = fg(x)
                        order, fails = [], 0
                        continue
                    self.log(f"  步 {k}: 線搜尋失敗，停")
                    break
                order = []
                continue
            fails = 0
            s_, y_ = x2 - x, g2 - g
            sy = float(s_ @ y_)
            if sy > 1e-10 * float(s_.norm() * y_.norm()):
                row = order.pop(0) if len(order) == m else len(order)
                S[row], Y[row] = s_, y_
                order.append(row)
                dy = d0 * y_
                o = np.array(order)
                cols = torch.stack([S @ y_, Y @ s_, Y @ dy]).cpu().numpy()[:, o]
                SY[o, row], SY[row, o], YDY[o, row], YDY[row, o] = cols[0], cols[1], cols[2], cols[2]
                gamma = sy / float(y_ @ dy)
            x, f, g = x2, f2, g2
            el = time.time() - self.t0
            e2 = max(f, 0) ** 0.5
            self.history.append((el, e2))
            if k % every == 0 or k <= 3:
                extra = ""
                if k % check == 0 and self.eval_dtype == torch.float32:
                    f64 = fg64 = self.fg(x[:nV].reshape(shapeV), x[nV:].reshape(shapeW), torch.float64)[0]
                    extra = f"  fp64 複核 {max(f64, 0) ** 0.5:.6f}"
                self.log(f"  步 {k}: error_2 = {e2:.6f}  步長 {step:g}  記憶 {len(order)}  函數 {self.evals} 次  {el:.0f} 秒{extra}")
                if ckpt is not None and time.time() - last_save > 60:
                    last_save = time.time()
                    self.V, self.W = x[:nV].reshape(shapeV).clone(), x[nV:].reshape(shapeW).clone()
                    self.save(ckpt)
            if seconds is not None and el > seconds:
                break
            if target is not None and e2 <= target:
                break
        self.V, self.W = x[:nV].reshape(shapeV).clone(), x[nV:].reshape(shapeW).clone()
        if ckpt is not None:
            self.save(ckpt)
        return self.e2_64()

    def e2_64(self):
        return max(self.fg(self.V, self.W, torch.float64)[0], 0) ** 0.5

    def state(self):
        U = self.V / self.V.norm(dim=-1, keepdim=True)
        return U.cpu().numpy(), self.W.cpu().numpy()

    def save(self, path):
        U, w = self.state()
        core.save_ckpt(path, U, w, history=np.array(self.history))
