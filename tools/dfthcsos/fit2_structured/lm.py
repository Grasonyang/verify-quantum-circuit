"""結構化 Levenberg-Marquardt（阻尼 Gauss-Newton + 預條件共軛梯度），在 GPU 上擬合 error_2。

為什麼不用一般的一階下降：殘差 r = Ts - X^T X 對 X 是二次，Gauss-Newton 矩陣乘向量有封閉式
    H dX = 2 [ G dX + (X dX^T) X ]，G = X X^T（(R*C) x (R*C)）
只用到 405 x 405 與 405 x 2926 的乘法，完全不碰 2926 x 2926。
每個外層步只需要一兩次「重」運算（X Ts，算 loss 與梯度），其餘都是 CG。

參數：v（不正規化的向量，X_rc = sum_b w_bc v_b v_b^T 是 v、w 的多項式）與 w >= 0。
  - 尺度規範（v_b -> a v_b、w_b -> w_b / a^2 不改變 X）：每個外層步開頭把 |v_b| 調回 1（精確，不改變模型）。
  - w >= 0 有兩種處理：
    mu=None（硬限制）：投影法。貼在 0 而且梯度想往負走的變數，這一步固定；走完再截成 >= 0，
      用截過之後的真實下降量和模型預測量的比值調整阻尼。
    mu=數字（懲罰，可做連續法）：w 可以是負的，目標加上 1/2 mu sum min(w, 0)^2。
      這一項本身也是最小平方（殘差 sqrt(mu) min(w, 0)），Gauss-Newton 矩陣是對角的 mu [w < 0]。
      mu 由小到大，最後再換成硬限制收尾。
  - 預條件與阻尼矩陣（precond="kron"）：H 的主要項有 Kronecker 結構
        w 的區塊：2 M_r (x) G_rr，M_r = P_r P_r^T（B x B，向量幾乎平行時接近奇異，CP 分解卡住的來源）
        v 的區塊：4 (K_r o N_r) (x) I_76，K_r = W_r G_rr W_r^T、N_r = U_r U_r^T（o 是逐元素乘）
    兩個都能用小矩陣的 Cholesky 精確求逆。precond="diag" 則只用 J^T J 的對角線。

混合精度：GB10 的 fp64 矩陣乘法比 fp32 慢約 30 倍（實測 gn_X 14 ms 對 0.5 ms）。
  loss 與梯度（重運算）用 fp64；CG 裡的所有東西（jvp、vjp、gn_X、預條件）用 fp32，
  CG 本來就只解到相對誤差 0.1，fp32 足夠。步的好壞永遠用 fp64 的真實 loss 判斷。

用法（細節見 fit.py）：
    from lm import Fitter;  ft = Fitter(tg, V, W);  ft.run(iters=200)
"""

import time

import numpy as np
import torch

import core


class Fitter:
    def __init__(self, tg, V, W, device="cuda", lam=1e-2, cg_iters=60, cg_tol=0.1, precond="kron",
                 ridge=1e-4, cg_dtype=torch.float32, mu=None, log=core.log):
        dt = torch.float64
        self.dev, self.log = device, log
        self.Ts = torch.tensor(tg["Ts"], device=device, dtype=dt)
        self.TT, self.offsym = tg["TT"] - tg["offsym"], tg["offsym"]  # ||Ts||_F^2 與常數
        self.sym = core.Sym(device, dt)
        self.cg_dt = cg_dtype
        self.sym_cg = core.Sym(device, cg_dtype)
        self.V = torch.tensor(np.asarray(V), device=device, dtype=dt).clone()
        self.W = torch.tensor(np.asarray(W), device=device, dtype=dt).clone()
        self.mu = mu
        if mu is None:
            self.W.clamp_(min=0)
        self.R, self.B, self.C = self.W.shape
        self.lam, self.nu = lam, 2.0
        self.cg_iters, self.cg_tol, self.precond, self.ridge = cg_iters, cg_tol, precond, ridge
        self.history = []  # (秒, error_2)
        self.t0 = time.time()
        self.heavy_count = 0
        self.cg_count = 0
        self.cache = None
        self.freeze_V = False  # True：向量固定，只擬權重
        self.as_rounds = 4  # 有界子問題的 active set 輪數
        self.cg_adapt, self.cg_max = True, 1500

    # ---- 模型與它的線性化 ----
    def gauge(self):
        """把每個 v_b 調成單位長，尺度併進 w（X 不變）。"""
        n = self.V.norm(dim=-1, keepdim=True)
        self.V /= n
        self.W *= n * n

    def build(self, V, W):
        """P (R,B,NS) 與 X (R,C,NS)。"""
        P = self.sym.outer(V)
        return P, torch.bmm(W.transpose(1, 2), P)

    def heavy(self, X):
        """一次重運算：error_2^2、對 X 的梯度（目標是 1/2 ||r||^2）、G = X X^T。"""
        Xf = X.reshape(-1, core.NS)
        A = Xf @ self.Ts
        G = Xf @ Xf.T
        e2sq = self.TT - 2 * torch.sum(A * Xf) + torch.sum(G * G) + self.offsym
        gX = -2 * (A - G @ Xf)
        self.heavy_count += 1
        return float(e2sq), gX.reshape(X.shape), G

    def jvp(self, V, W, P, dV, dW):
        """(dV, dW) -> dX。"""
        s = self.sym if V.dtype == torch.float64 else self.sym_cg
        dP = (dV[..., s.i0] * V[..., s.i1] + V[..., s.i0] * dV[..., s.i1]) * s.wgt
        return torch.bmm(dW.transpose(1, 2), P) + torch.bmm(W.transpose(1, 2), dP)

    def vjp(self, V, W, P, gX):
        """gX -> (gV, gW)，jvp 的轉置。"""
        s = self.sym if V.dtype == torch.float64 else self.sym_cg
        gW = torch.bmm(P, gX.transpose(1, 2))
        gP = torch.bmm(W, gX) * s.wgt
        gV = torch.zeros_like(V)
        gV.index_add_(2, s.i0, gP * V[..., s.i1])
        gV.index_add_(2, s.i1, gP * V[..., s.i0])
        return gV, gW

    def gn_X(self, X, G, dX):
        """Gauss-Newton：H dX = 2 [G dX + (X dX^T) X]。"""
        Xf, dXf = X.reshape(-1, core.NS), dX.reshape(-1, core.NS)
        return (2 * (G @ dXf + (Xf @ dXf.T) @ Xf)).reshape(X.shape)

    def diag(self, V, W, P, X, G):
        """J^T J 的對角線（v 已經是單位長）。"""
        R, B, C = self.R, self.B, self.C
        Gd = torch.diagonal(G).reshape(R, 1, C)
        XP = torch.bmm(P, X.transpose(1, 2))  # (R,B,C)：<X_rc, P_rb>
        dW = 2 * (XP * XP + Gd)  # |P_rb|^2 = 1
        # v：d = sym(e_p v^T + v e_p^T)；對角線 = 2 (sum_c w_bc <X_rc, d>)^2 + 2 (w_b^T G_rr w_b) |d|^2
        s = self.sym if V.dtype == torch.float64 else self.sym_cg
        Y = torch.bmm(W, X) * s.wgt  # (R,B,NS)：sum_c w_bc X_rc
        q = torch.zeros_like(V)
        q.index_add_(2, s.i0, Y * V[..., s.i1])
        q.index_add_(2, s.i1, Y * V[..., s.i0])
        wGw = torch.einsum("rbc,rcd,rbd->rb", W, self.Grr(G), W).unsqueeze(-1)
        dV = 2 * q * q + 2 * wGw * (2 + 2 * V * V)
        return dV, dW

    def Grr(self, G):
        R, C = self.R, self.C
        return torch.stack([G[r * C:(r + 1) * C, r * C:(r + 1) * C] for r in range(R)])

    def make_precond(self, V, W, P, X, G):
        """回傳 (apply_D, apply_Dinv)：阻尼矩陣 D 與它的逆，作用在 (xV, xW) 上。"""
        if self.precond == "diag":
            dV, dW = self.diag(V, W, P, X, G)
            dV = dV.clamp_min(1e-12 * float(dV.max()))
            dW = dW.clamp_min(1e-12 * float(dW.max()))
            return (lambda a, b: (dV * a, dW * b)), (lambda a, b: (a / dV, b / dW))
        eyeB = torch.eye(self.B, device=self.dev, dtype=V.dtype)
        eyeC = torch.eye(self.C, device=self.dev, dtype=V.dtype)
        N_ = torch.bmm(V, V.transpose(1, 2))
        G0 = self.Grr(G)
        ridge = self.ridge
        while True:  # 分解失敗（數值上不正定）就把 ridge 加大 10 倍再試
            M = N_ * N_ + ridge * eyeB
            Gr = G0 + ridge * torch.diagonal(G0, dim1=1, dim2=2).mean(dim=1).reshape(-1, 1, 1) * eyeC
            K = torch.bmm(torch.bmm(W, Gr), W.transpose(1, 2)) * N_
            K = 4 * (K + (ridge * torch.diagonal(K, dim1=1, dim2=2).mean(dim=1).reshape(-1, 1, 1) + 1e-30) * eyeB)
            (LM, i1), (LG, i2), (LK, i3) = (torch.linalg.cholesky_ex(A) for A in (M, Gr, K))
            if int(i1.max()) == 0 and int(i2.max()) == 0 and int(i3.max()) == 0:
                break
            ridge *= 10

        # 明確算出逆矩陣（小矩陣），CG 裡只做 bmm：比每次 cholesky_solve 快
        Mi, Gi, Ki = torch.cholesky_inverse(LM), torch.cholesky_inverse(LG), torch.cholesky_inverse(LK)

        def apply_D(a, b):
            return torch.bmm(K, a), 2 * torch.bmm(torch.bmm(M, b), Gr)

        def apply_Dinv(a, b):
            return torch.bmm(Ki, a), 0.5 * torch.bmm(torch.bmm(Mi, b), Gi)

        return apply_D, apply_Dinv

    # ---- 一個外層步 ----
    def step(self):
        self.gauge()
        V, W = self.V, self.W
        if self.cache is None:
            P, X = self.build(V, W)
            self.cache = (P, X) + self.heavy(X)
        P, X, f, gX, G = self.cache
        gV, gW_full = self.vjp(V, W, P, gX)
        mu = self.mu
        if mu is None:
            free = (W > 0) | (gW_full < 0)
            pen, negmask = 0.0, None
        else:
            free = torch.ones_like(W, dtype=torch.bool)
            Wn = W.clamp_max(0)
            pen = 0.5 * mu * float((Wn * Wn).sum())
            gW_full = gW_full + mu * Wn
            negmask = (W < 0).to(self.cg_dt) * mu
        # 以下全部是 CG 用的低精度副本
        c = self.cg_dt
        V64, W64 = V, W
        V, W, P, X, G = V.to(c), W.to(c), P.to(c), X.to(c), G.to(c)
        gV, gW_full = gV.to(c), gW_full.to(c)
        if self.freeze_V:
            gV = torch.zeros_like(gV)
        gW = gW_full * free
        D, Dinv = self.make_precond(V, W, P, X, G)

        def H(xV, xW):
            hV, hW = self.vjp(V, W, P, self.gn_X(X, G, self.jvp(V, W, P, xV, xW)))
            if negmask is not None:
                hW = hW + negmask * xW
            if self.freeze_V:
                hV = torch.zeros_like(hV)
            return hV, hW

        def dot(aV, aW, bV, bW):
            return (aV * bV).sum() + (aW * bW).sum()

        for attempt in range(40):
            lam = self.lam
            # 有界的二次子問題：min 1/2 x^T (H + lam D) x + g^T x，限制 W + xW >= 0。
            # 近似解法（預測-修正的 active set）：先在 free 的變數上解 CG；會被推成負的 w 直接定在
            # xW = -W（剛好到 0）並從 free 移除，把它們的影響搬到右邊再解一次，重複幾輪。
            # 這樣截斷後的步仍然是模型的（近似）最小點，rho 才會接近 1。
            xV, xW = torch.zeros_like(V), torch.zeros_like(W)
            mask = free.clone()
            n_cg = 0
            for rnd in range(self.as_rounds if mu is None else 1):
                aV, aW = H(xV, xW)
                dV_, dW_ = D(xV, xW)
                rV = -gV - aV - lam * dV_
                rW = (-gW_full - aW - lam * dW_) * mask
                if self.freeze_V:
                    rV = torch.zeros_like(rV)
                zV, zW = Dinv(rV, rW)
                zW = zW * mask
                pV, pW = zV.clone(), zW.clone()
                rz = dot(rV, rW, zV, zW)
                rz0 = float(rz)
                if rnd == 0:
                    rz_first = rz0
                for it in range(1, self.cg_iters + 1):
                    hV, hW = H(pV, pW)
                    dV_, dW_ = D(pV, pW)
                    hV = hV + lam * dV_
                    hW = (hW + lam * dW_) * mask
                    alpha = rz / dot(pV, pW, hV, hW)
                    xV += alpha * pV
                    xW += alpha * pW
                    rV -= alpha * hV
                    rW -= alpha * hW
                    zV, zW = Dinv(rV, rW)
                    zW = zW * mask
                    rz_new = dot(rV, rW, zV, zW)
                    n_cg += 1
                    if it % 5 == 0 and float(rz_new) < self.cg_tol**2 * rz_first:
                        break
                    beta = rz_new / rz
                    rz = rz_new
                    pV = zV + beta * pV
                    pW = zW + beta * pW
                if mu is not None:
                    break
                viol = mask & (W + xW < 0)
                n_viol = int(viol.sum())
                if n_viol == 0:
                    break
                xW = torch.where(viol, -W, xW)
                mask = mask & ~viol
            self.cg_count += n_cg
            # 投影後的真實步；被拒絕時先沿同一方向縮短（不用重解 CG）
            for scale in (1.0, 0.5, 0.25, 0.1):
                W_new = W64 + scale * xW.double()
                if mu is None:
                    W_new = W_new.clamp_min(0)
                sW, sV = (W_new - W64).to(c), scale * xV
                V_new = V64 + sV.double()
                hV, hW = H(sV, sW)
                lin = float(dot(gV, gW_full, sV, sW))
                pred = -(lin + 0.5 * float(dot(hV, hW, sV, sW)))  # 1/2 ||r||^2 的預測下降量
                P2, X2 = self.build(V_new, W_new)
                f2, gX2, G2 = self.heavy(X2)
                pen2 = 0.0 if mu is None else 0.5 * mu * float((W_new.clamp_max(0) ** 2).sum())
                actual = 0.5 * (f - f2) + pen - pen2
                rho = actual / pred if pred > 0 else -1.0
                if actual > 0:
                    break
            if actual > 0:
                self.V, self.W = V_new, W_new
                self.cache = (P2, X2, f2, gX2, G2)
                if scale == 1.0 and rho > 0:
                    self.lam = max(lam * max(1 / 3, 1 - (2 * rho - 1) ** 3), 1e-10)
                    self.nu = 2.0
                    # 模型很準（rho 接近 1）而且 CG 是被上限截斷的：下一步多給 CG 幾次（同一個二次模型裡，
                    # 連續的 CG 比重新開始有效率）；模型不準就減少
                    if self.cg_adapt:
                        if rho > 0.8 and n_cg >= self.cg_iters:
                            self.cg_iters = min(int(self.cg_iters * 1.5), self.cg_max)
                        elif rho < 0.4:
                            self.cg_iters = max(self.cg_iters // 2, 30)
                else:
                    self.lam = lam * self.nu
                    self.nu = min(self.nu * 2, 64.0)
                return {"e2": max(f2, 0) ** 0.5, "rho": rho, "lam": lam, "cg": n_cg, "accepted": True, "scale": scale}
            self.lam = lam * self.nu
            self.nu = min(self.nu * 2, 64.0)
        return {"e2": max(f, 0) ** 0.5, "rho": rho, "lam": lam, "cg": n_cg, "accepted": False, "scale": 0.0}

    def e2(self):
        P, X = self.build(self.V, self.W)
        return max(self.heavy(X)[0], 0) ** 0.5

    def neg_mass(self):
        """負權重的總量 sum |min(w, 0)|（正規化後的 w）。"""
        n = self.V.norm(dim=-1, keepdim=True)
        return float((self.W * n * n).clamp_max(0).abs().sum())

    def state(self):
        """正規化後的 (U, w) numpy。"""
        n = self.V.norm(dim=-1, keepdim=True)
        return (self.V / n).cpu().numpy(), (self.W * n * n).cpu().numpy()

    def run(self, iters, ckpt=None, every=10, seconds=None, target=None):
        last_save = time.time()
        for k in range(1, iters + 1):
            info = self.step()
            el = time.time() - self.t0
            self.history.append((el, info["e2"]))
            if k % every == 0 or k <= 5 or not info["accepted"]:
                self.log(f"  步 {k}: error_2 = {info['e2']:.6f}  lam {info['lam']:.2e}  rho {info['rho']:.2f}  "
                         f"縮 {info['scale']:g}  cg {info['cg']}/{self.cg_iters}  累計 cg {self.cg_count}  重 {self.heavy_count}  "
                         + ("" if self.mu is None else f"mu {self.mu:g} 負量 {self.neg_mass():.3f}  ") + f"{el:.0f} 秒")
                if ckpt is not None and time.time() - last_save > 60:
                    last_save = time.time()
                    U, w = self.state()
                    core.save_ckpt(ckpt, U, w, e2=info["e2"], history=np.array(self.history))
            if not info["accepted"]:
                self.log("  找不到下降的步，停")
                break
            if seconds is not None and el > seconds:
                break
            if target is not None and info["e2"] <= target:
                break
        if ckpt is not None:
            U, w = self.state()
            core.save_ckpt(ckpt, U, w, e2=self.history[-1][1], history=np.array(self.history))
        return self.history[-1][1]
