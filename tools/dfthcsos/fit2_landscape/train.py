"""批次一階訓練器：K 個起點放在最前面的批次維度一起跑 Adam。

重點（都可以用參數開關，方便比較）：
  - 梯度手算：dL/dX = 4 (X X^T X - X T)，只要一次 X@T，比「先算殘差再自動微分」省一半以上。
  - 列前置調整（precond）：dL/dX 左乘 (X X^T + eps I)^-1（ScaledGD 的做法），
    抵銷 T 特徵值跨四個數量級造成的病態；再由自動微分傳回 (U, w)。
  - 向量參數化：free（直角座標，u = v/|v|，每步重新單位化）或 givens（提交用的樹上的角度）。
  - 權重參數化：clamp（投影到 w >= 0）、abs（w = |p|）、square（w = p^2）、signed（不限正負）。
  - 餘弦學習率 + 暖重啟；連續減半（halving）淘汰差的起點。
loss 的準確值另外用殘差式算（fp32 也準），只在記錄點算。
"""

import core  # 一定要最先 import：它在 numpy 載入前把 BLAS 設成單執行緒
import math

import numpy as np
import torch



class Adam:
    """自己寫的 Adam：狀態可以依批次索引挑選（連續減半要用）；學習率可以每個起點不同。

    amsgrad：二階動差取歷史最大值。接近收斂時梯度變小，原版 Adam 的步長會被雜訊放大而炸掉
    （實測從收斂點用固定學習率續跑 1,500 步，error_2 0.035 → 0.119），AMSGrad 不會。
    """

    def __init__(self, params, betas=(0.9, 0.999), eps=1e-8, amsgrad=True):
        self.b1, self.b2, self.eps, self.amsgrad = *betas, eps, amsgrad
        self.warm = 300
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]
        self.vmax = [torch.zeros_like(p) for p in params] if amsgrad else None
        self.t = 0

    def step(self, params, grads, lrs):
        self.t += 1
        c1, c2 = 1 - self.b1**self.t, 1 - self.b2**self.t
        # 暖身：剛重設時 Adam 的第一步是「每個座標都走 lr」，13.8 萬個權重同向動一點點，
        # E_gap（-559 + 563 的差）就會變 50、error_2 從 0.035 跳到 0.47。所以前 warm 步把步長線性放大。
        ramp = min(1.0, self.t / self.warm)
        lrs = [lr * ramp for lr in lrs]
        for i, (p, g, m, v, lr) in enumerate(zip(params, grads, self.m, self.v, lrs)):
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            if self.amsgrad:
                torch.maximum(self.vmax[i], v, out=self.vmax[i])
                v = self.vmax[i]
            upd = m / ((v / c2).sqrt_().add_(self.eps))
            if torch.is_tensor(lr):
                upd.mul_(lr.reshape(-1, *([1] * (p.dim() - 1))) / c1)
                p.sub_(upd)
            else:
                p.add_(upd, alpha=-lr / c1)

    def states(self):
        return [self.m, self.v] + ([self.vmax] if self.amsgrad else [])

    def add_param(self, p):
        for st in self.states():
            st.append(torch.zeros_like(p))

    def select(self, idx):
        self.m = [m[idx].clone() for m in self.m]
        self.v = [v[idx].clone() for v in self.v]
        if self.amsgrad:
            self.vmax = [v[idx].clone() for v in self.vmax]

    def reset(self):
        for st in self.states():
            for x in st:
                x.zero_()
        self.t = 0


def cosine_lr(step, cycle, lr_max, lr_min, mult=1.0):
    """餘弦 + 暖重啟：第 i 個週期長度 cycle * mult^i。回傳 (lr 比例, 是否剛重啟)。"""
    i, start, length = 0, 0, cycle
    while step >= start + length:
        start += length
        length = max(1, int(length * mult))
        i += 1
    frac = (step - start) / length
    return lr_min + (lr_max - lr_min) * 0.5 * (1 + math.cos(math.pi * frac)), step == start and i > 0


def decode_tree(theta, tree):
    """Givens 樹：角度 (…, 75) 弧度 → 單位向量 (…, 76)，可微分。"""
    cos, sin = torch.cos(theta), torch.sin(theta)
    cols = [None] * core.N
    cols[0] = torch.ones(theta.shape[:-1], device=theta.device, dtype=theta.dtype)
    for k, (p, c) in enumerate(tree):
        a = cols[p]
        cols[p] = cos[..., k] * a
        cols[c] = sin[..., k] * a
    return torch.stack(cols, dim=-1)


def encode_tree(U, tree):
    """單位向量 → 樹上的角度（弧度），numpy；decode_tree 的反函式。"""
    U = np.asarray(U, dtype=np.float64)
    theta = np.zeros(U.shape[:-1] + (core.N - 1,))
    amp = U.copy()
    for k in range(len(tree) - 1, -1, -1):  # 由後往前把 child 的幅度併回 parent
        p, c = tree[k]
        theta[..., k] = np.arctan2(amp[..., c], amp[..., p])
        amp[..., p] = np.hypot(amp[..., p], amp[..., c])
    return theta


class Fit:
    """K 個起點的狀態與一步更新。"""

    def __init__(self, tg, U, w, vec="free", wpar="clamp", precond=0.0, tree=None, betas=(0.9, 0.999), rank=600):
        dev, dt = tg.device, tg.dtype
        self.tg, self.vec, self.wpar, self.precond, self.tree = tg, vec, wpar, precond, tree
        self.lowrank = tg.lowrank(rank) if rank else None  # rank = 0：用完整的 T
        self.beta, self.delta = 0.0, 1e-3  # 加權 loss 的指數與特徵值下限（見 grads）
        lam, Q = tg.eig()
        kk = rank if rank else 600
        self.Qk = torch.tensor(Q[:, :kk], device=dev, dtype=dt)
        self.lamk = torch.tensor(np.clip(lam[:kk], 0, None), device=dev, dtype=dt)
        U = torch.as_tensor(U, device=dev, dtype=dt)
        w = torch.as_tensor(w, device=dev, dtype=dt)
        if U.dim() == 3:
            U, w = U[None], w[None]
        if vec == "givens":
            self.pv = torch.tensor(encode_tree(U.cpu().numpy(), tree), device=dev, dtype=dt)
        else:
            self.pv = U.clone()
        if wpar == "square":
            self.pw = w.clamp_min(0).sqrt()
        else:
            self.pw = w.clone()
        self.mask = None  # (K, R, B, C) 的 0/1：被修剪掉的向量、欄、群的權重固定為 0（見 ladder.py）
        self.ph = None  # h (K, R, C)：只有開 lambda 懲罰時才訓練（見 enable_lambda）
        self.lam_rho = 0.0
        self.opt = Adam([self.pv, self.pw], betas=betas)
        self.K = U.shape[0]
        self.ids = list(range(self.K))  # 還活著的起點原本的編號

    def enable_lambda(self, h, rho=10.0, max_pct=0.2, margin=1e-5, ref=46.8625, project=True):
        """把 h 加進參數，並限制 lambda_eff <= ref*(1+max_pct%)、E_gap >= 下限 + margin。

        project=True（預設）：Adam 只看 error_2 的梯度；每步之後若違反限制，沿限制的梯度做一次牛頓投影拉回來
        （投影梯度法）。這樣 error_2 只在限制面的法向被擋住。
        project=False：改用懲罰項加進梯度。實測懲罰項一開一關，梯度很大，Adam 的二階動差被它灌爆，
        error_2 幾乎不再下降（0.26 → 0.21 / 2,000 步），而且重設 Adam 時會把 E_gap 的平衡踢壞。
        """
        h = torch.as_tensor(h, device=self.pv.device, dtype=self.pv.dtype)
        self.ph = (h[None] if h.dim() == 2 else h).clone()
        self.lam_project = project
        self.lam_rho, self.lam_max2 = (0.0 if project else rho), (ref * (1 + max_pct / 100)) ** 2
        self.gap_min = core.E_GAP_FLOOR + margin
        if not project:
            self.opt.add_param(self.ph)
        self.last_lam = None

    def project_lambda(self, iters=1):
        """牛頓投影：違反的限制 c > 0 時，theta <- theta - c * grad c / |grad c|^2（每個起點各自做）。"""
        for _ in range(iters):
            with torch.enable_grad():
                U_ = self.pv.detach().double().requires_grad_(True)
                w_ = self.pw.detach().double().requires_grad_(True)
                h_ = self.ph.detach().double().requires_grad_(True)
                lt = self.tg.lam_terms(U_, w_, h_)
                cons = [1 - lt["E_gap"] / self.gap_min, lt["lambda_eff"] ** 2 / self.lam_max2 - 1]
                grads = [torch.autograd.grad(c.sum(), [U_, w_, h_], retain_graph=True) for c in cons]
            self.last_lam = {k: v.detach() for k, v in lt.items()}
            done = True
            with torch.no_grad():
                for c, (gU, gw, gh) in zip(cons, grads):
                    viol = c.detach().clamp_min(0)  # (K,)
                    if float(viol.max()) <= 0:
                        continue
                    done = False
                    gU = gU - (gU * U_).sum(-1, keepdim=True) * U_  # 球面的切方向
                    if self.wpar == "clamp":
                        gw = gw * ((w_ > 0) | (gw < 0))  # 貼在 0 的權重不往負的方向推
                    if self.mask is not None:
                        gw = gw * self.mask
                        gh = gh * self.mask.amax(dim=-2)
                    n2 = gU.pow(2).sum((1, 2, 3)) + gw.pow(2).sum((1, 2, 3)) + gh.pow(2).sum((1, 2))
                    s = (viol / n2.clamp_min(1e-30))
                    dt = self.pv.dtype
                    self.pv.sub_((s[:, None, None, None] * gU).to(dt))
                    self.pw.sub_((s[:, None, None, None] * gw).to(dt))
                    self.ph.sub_((s[:, None, None] * gh).to(dt))
                self.pv.div_(self.pv.norm(dim=-1, keepdim=True))
                if self.wpar == "clamp":
                    self.pw.clamp_(min=0)
                self.ph.clamp_(min=0)
            if done:
                break

    def lam_grads(self, U, w):
        """lambda 懲罰對 (U, w, h) 的梯度（float64、自動微分；h1' 只有 76x76，很便宜）。"""
        with torch.enable_grad():
            U_ = U.detach().double().requires_grad_(True)
            w_ = w.detach().double().requires_grad_(True)
            h_ = self.ph.detach().double().requires_grad_(True)
            lt = self.tg.lam_terms(U_, w_, h_)
            c1 = torch.relu(lt["lambda_eff"] ** 2 / self.lam_max2 - 1)
            c2 = torch.relu(1 - lt["E_gap"] / self.gap_min)
            pen = self.lam_rho * (c1 * c1 + c2 * c2)
            gU, gw, gh = torch.autograd.grad(pen.sum(), [U_, w_, h_])
        self.last_lam = {k: v.detach() for k, v in lt.items()}
        dt = self.pv.dtype
        return gU.to(dt), gw.to(dt), gh.to(dt)

    def U(self, pv=None):
        pv = self.pv if pv is None else pv
        if self.vec == "givens":
            return decode_tree(pv, self.tree)
        return pv / pv.norm(dim=-1, keepdim=True)

    def w(self, pw=None):
        pw = self.pw if pw is None else pw
        if self.wpar == "square":
            return pw * pw
        if self.wpar == "abs":
            return pw.abs()
        return pw

    def grads(self):
        """全部手算的梯度（不用自動微分，Givens 參數化除外）。回傳 (pv 的梯度, pw 的梯度)。

        dL/dX = 4 (X X^T X - X T)；T 可用前 k 個特徵對近似（self.lowrank）。
        """
        tg = self.tg
        with torch.no_grad():
            if self.vec == "givens":
                with torch.enable_grad():
                    pv = self.pv.detach().requires_grad_(True)
                    U = decode_tree(pv, self.tree)
            else:
                U = self.pv
            w = self.w()
            R, B, C = w.shape[-3:]
            X = tg.columns(U, w)
            if torch.is_tensor(self.beta):
                # 每個起點自己的指數（beta = 0 的起點就是原本的 loss，只是 T 用前 k 個特徵對）
                Qk, lam = self.Qk, self.lamk
                bt = self.beta.to(lam.dtype)[:, None]
                D = ((lam + self.delta) / (lam[0] + self.delta))[None, :] ** (-bt)  # (K, k)
                c = ((self.delta / (lam[0] + self.delta)) ** (-bt))[:, :, None]  # (K, 1, 1)
                XQ = X @ Qk
                Yx = (XQ * (D[:, None, :] - c)) @ Qk.T + c * X
                A = Yx @ X.mT
                G = 4 * (A @ Yx - (XQ * (D * lam * D)[:, None, :]) @ Qk.T)
            elif self.beta > 0:
                # 加權的 loss：||W (T - X^T X) W||^2，W^2 = M = Q (lam + delta)^-beta Q^T（最大特徵方向的權重定為 1）。
                # 小特徵值方向被放大，條件數從 lam_max/lam_min 降到它的 (1 - beta) 次方；beta 逐步退到 0 就回到原本的 loss。
                Qk, lam = self.Qk, self.lamk
                D = ((lam + self.delta) / (lam[0] + self.delta)) ** (-self.beta)
                c = float((self.delta / (float(lam[0]) + self.delta)) ** (-self.beta))
                XQ = X @ Qk
                Yx = (XQ * (D - c)) @ Qk.T + c * X  # X M
                A = Yx @ X.mT  # X M X^T
                G = 4 * (A @ Yx - (XQ * (D * lam * D)) @ Qk.T)
            else:
                A = X @ X.mT
                XT = (X @ self.lowrank[0]) @ self.lowrank[1] if self.lowrank is not None else X @ tg.Ts
                G = 4 * (A @ X - XT)
            if self.precond > 0:
                n = A.shape[-1]
                eps = self.precond * torch.diagonal(A, dim1=-2, dim2=-1).mean(-1)
                Areg = A + eps[:, None, None] * torch.eye(n, device=A.device, dtype=A.dtype)
                G = torch.cholesky_solve(G, torch.linalg.cholesky(Areg))  # A + eps I 的條件數約 1e4，fp32 夠用
            Gm = tg.grad_mat(G).reshape(-1, R, C, core.N, core.N)
            Ud = U.detach()
            Y = (Gm.reshape(-1, R, C * core.N, core.N) @ Ud.transpose(-1, -2)).reshape(-1, R, C, core.N, B)  # Gsym_c u_b
            gw = 0.5 * torch.einsum("krcpb,krbp->krbc", Y, U.detach())
            gu = torch.einsum("krcpb,krbc->krbp", Y, w)
            self.gh = None
            if self.lam_rho > 0:
                lU, lw, self.gh = self.lam_grads(Ud, w)
                gu, gw = gu + lU, gw + lw
            if self.vec == "givens":
                gv, = torch.autograd.grad(U, pv, grad_outputs=gu)
            else:
                gv = gu - (gu * U).sum(-1, keepdim=True) * U  # 投影到球面的切空間
            if self.wpar == "square":
                gw = 2 * self.pw * gw
            elif self.wpar == "abs":
                gw = torch.sign(self.pw) * gw
        return gv, gw

    def step(self, lr_v, lr_w):
        gv, gw = self.grads()
        if self.lam_rho > 0:
            self.opt.step([self.pv, self.pw, self.ph], [gv, gw, self.gh], [lr_v, lr_w, lr_w])
            self.ph.clamp_(min=0)
            if self.mask is not None:
                self.ph.mul_(self.mask.amax(dim=-2))  # 不存在的欄 h = 0
        else:
            self.opt.step([self.pv, self.pw], [gv, gw], [lr_v, lr_w])
        with torch.no_grad():
            if self.vec == "free":
                self.pv.div_(self.pv.norm(dim=-1, keepdim=True))
            if self.wpar == "clamp":
                self.pw.clamp_(min=0)
            if self.mask is not None:
                self.pw.mul_(self.mask)
        if self.ph is not None and getattr(self, "lam_project", False):
            self.project_lambda(iters=2)
        return gv, gw

    @torch.no_grad()
    def loss(self):
        """準確的 error_2（每個起點一個），殘差式；分批算避免記憶體尖峰。"""
        U, w = self.U(), self.w()
        return torch.cat([self.tg.e2sq(U[k:k + 1], w[k:k + 1]) for k in range(U.shape[0])]).clamp_min(0).sqrt()

    def select(self, idx):
        idx = torch.as_tensor(idx, device=self.pv.device)
        self.pv, self.pw = self.pv[idx].clone(), self.pw[idx].clone()
        if self.ph is not None:
            self.ph = self.ph[idx].clone()
        if self.mask is not None:
            self.mask = self.mask[idx].clone()
        self.opt.select(idx)
        self.ids = [self.ids[i] for i in idx.tolist()]
        self.K = len(self.ids)

    def numpy(self, k=0):
        return self.U()[k].detach().double().cpu().numpy(), self.w()[k].detach().double().cpu().numpy()


def run(fit, steps, lr_v, lr_w, cycle=None, lr_min=0.02, mult=1.0, eval_every=500, halve_at=(), log=core.log,
        tag="", ckpt=None, history=None, beta0=0.0, beta_steps=0, beta_pow=1.0,
        swap_every=0, n_swap=6, swap_ratio=1.5, swap_until=None, plans=None):
    """跑 steps 步。halve_at：這些步數時留下較好的一半。回傳歷史紀錄（list of dict）。

    plans：每個起點一個 dict，可覆寫 lr（倍率）、beta、beta_steps、beta_cycle（beta 每隔幾步重新拉高）、cycle、lr_min。
    """
    history = [] if history is None else history
    cycle = steps if cycle is None else cycle
    base = {"lr": 1.0, "lrv": 1.0, "lrw": 1.0, "beta_pow": beta_pow, "beta": beta0, "beta_steps": beta_steps, "beta_cycle": 0, "cycle": cycle, "lr_min": lr_min,
            "mult": mult}
    plans = [dict(base, **(p or {})) for p in (plans or [None] * fit.K)]
    for p in plans:
        p["cycle"] = int(p["cycle"]) or steps
    dev = fit.pv.device
    per_start = any(p != plans[0] for p in plans)
    best = None
    for s in range(steps):
        fs, bs = [], []
        for i in fit.ids:
            p = plans[i]
            f, _ = cosine_lr(s, p["cycle"], 1.0, p["lr_min"], p["mult"])
            fs.append(f * p["lr"])
            sb = s % int(p["beta_cycle"]) if p["beta_cycle"] else s
            bs.append(p["beta"] * max(0.0, 1 - sb / p["beta_steps"]) ** p["beta_pow"] if p["beta_steps"] else 0.0)
        if per_start:
            ft = torch.tensor(fs, device=dev, dtype=fit.pv.dtype)
            fv = torch.tensor([plans[i]["lrv"] for i in fit.ids], device=dev, dtype=fit.pv.dtype)
            fw = torch.tensor([plans[i]["lrw"] for i in fit.ids], device=dev, dtype=fit.pv.dtype)
            fit.beta = torch.tensor(bs, device=dev, dtype=fit.pv.dtype) if max(bs) > 0 else 0.0
            gv, gw = fit.step(lr_v * ft * fv, lr_w * ft * fw)
        else:
            fit.beta = bs[0]
            gv, gw = fit.step(lr_v * fs[0], lr_w * fs[0])
        if (s + 1) % eval_every == 0 or s + 1 == steps:
            e2 = fit.loss()
            rec = {"tag": tag, "step": s + 1, "lr": fs, "beta": bs, "ids": list(fit.ids),
                   "e2": [round(float(x), 6) for x in e2],
                   "gv": float(gv.norm() / math.sqrt(fit.K)), "gw": float(gw.norm() / math.sqrt(fit.K))}
            history.append(rec)
            if fit.ph is not None and fit.last_lam is not None:
                ll = fit.last_lam
                log(f"{tag}         lambda_eff {[round(float(x), 4) for x in ll['lambda_eff']]} "
                    f"E_gap {[round(float(x), 5) for x in ll['E_gap']]} pos {[round(float(x), 3) for x in ll['pos']]}")
                rec["lambda_eff"] = [float(x) for x in ll["lambda_eff"]]
                rec["E_gap"] = [float(x) for x in ll["E_gap"]]
            log(f"{tag} {s + 1:7d} lr {fs[0]:.3f} beta {bs[0]:.2f} e2 " + " ".join(f"{float(x):.5f}" for x in e2)
                + f" |gv| {rec['gv']:.1e} |gw| {rec['gw']:.1e}")
            k = int(e2.argmin())
            if ckpt is not None and torch.isfinite(e2[k]) and (best is None or float(e2[k]) < best):
                best = float(e2[k])
                U, w = fit.numpy(k)
                hk = None if fit.ph is None else fit.ph[k].detach().double().cpu().numpy()
                core.save_ckpt(ckpt, U, w, hk, e2=best, step=s + 1)
            if not torch.isfinite(e2).all():
                keep = torch.nonzero(torch.isfinite(e2)).flatten()
                if len(keep) == 0:
                    log("全部發散，停止")
                    break
                fit.select(keep)
        if swap_every and (s + 1) % swap_every == 0 and (swap_until is None or s + 1 <= swap_until):
            refresh(fit, n_swap=n_swap, ratio=swap_ratio, log=log, tag=tag)
        if (s + 1) in halve_at and fit.K > 1:
            e2 = fit.loss()
            keep = torch.argsort(e2)[: max(1, fit.K // 2)]
            fit.select(keep)
            log(f"{tag} 連續減半：留下 {fit.ids}")
    return history


# ---------------------------------------------------------------------------
# 換向量（column generation）：把最沒用的向量換成「梯度矩陣最負的特徵向量」
# ---------------------------------------------------------------------------
#
# 診斷的結論是瓶頸在向量（字典）：向量固定時，核心放寬成任意對稱矩陣也只從 0.035 降到 0.030，
# 而向量的梯度已經很小。一階方法只能連續地挪動現有向量；這裡加一個離散的動作：
#   對群 r 的欄 d，dL/dX_d 攤回 76x76 的對稱矩陣 Gsym_d。新增一個向量 v、在欄 d 給權重 omega >= 0，
#   loss 的一階變化是 1/2 omega v^T Gsym_d v。所以 Gsym_d 最負的特徵向量就是「最該加進字典的方向」
#   （對現有向量，權重最佳時 u^T Gsym u >= 0；字典以外的方向卻可以是負的）。
#   二階：L(s) ≈ L + s a + s^2 b，a = 1/2 sum_d q_d omega_d，b = 2|y|^2 + 2 (y.p)^2，y = sum_d omega_d x_d。
#   預估收益 a^2 / 4b；現有向量 b 拿掉的預估損失 = 2|y_b|^2 + 2 (y_b.p_b)^2 - sum_c w_bc dL/dw_bc。
#   收益 > ratio * 損失 才換。


@torch.no_grad()
def refresh(fit, n_swap=6, ratio=1.5, sim_max=0.95, log=core.log, tag=""):
    """每個起點、每一群最多換 n_swap 個向量。回傳換掉的總數。"""
    tg = fit.tg
    assert fit.vec == "free" and fit.wpar in ("clamp", "signed")
    U, w = fit.pv, fit.pw
    K, R, B, C = w.shape
    Nn = core.N
    before = fit.loss()
    total = 0
    for k in range(K):
        X = tg.columns(U[k], w[k])  # (RC, D)
        A = X @ X.mT
        G = 4 * (A @ X - (X @ fit.lowrank[0]) @ fit.lowrank[1]) if fit.lowrank is not None else 4 * (A @ X - X @ tg.Ts)
        Gm = tg.grad_mat(G).reshape(R, C, Nn, Nn)
        Xr = X.reshape(R, C, -1)
        xn = (Xr * Xr).sum(-1)  # (R, C)
        # 現有向量的重要度
        P = tg.sym_outer(U[k])  # (R, B, D)
        y = w[k] @ Xr  # (R, B, D)
        gw = 0.5 * torch.einsum("rcpq,rbp,rbq->rbc", Gm, U[k], U[k])
        imp = 2 * (y * y).sum(-1) + 2 * ((y * P).sum(-1)) ** 2 - (w[k] * gw).sum(-1)  # (R, B)
        # 候選：每欄最負的特徵向量
        mu, vec = torch.linalg.eigh(Gm.double())
        V = vec[..., 0].to(U.dtype)  # (R, C, 76)
        q = torch.einsum("rcp,rdpq,rcq->rcd", V, Gm, V)  # v_c^T Gsym_d v_c
        Pv = tg.sym_outer(V)  # (R, C, D)
        xp = Pv @ Xr.mT  # (R, C, C)：p_c . x_d
        om = (-q / (8 * (xn[:, None, :] + xp * xp))).clamp_min(0)  # 各欄獨立的最佳權重
        a = 0.5 * (q * om).sum(-1)  # (R, C)
        yv = om @ Xr  # (R, C, D)
        b = 2 * (yv * yv).sum(-1) + 2 * ((yv * Pv).sum(-1)) ** 2
        s = (-a / (2 * b)).clamp(0, 1)
        gain = -(s * a + s * s * b)  # 預估收益（正的才好）
        for r in range(R):
            order_new = torch.argsort(gain[r], descending=True).tolist()
            order_old = torch.argsort(imp[r]).tolist()
            taken, i_old = [], 0
            for c in order_new:
                if len(taken) >= n_swap:
                    break
                v = V[r, c]
                if taken and float((torch.stack([V[r, t] for t in taken]) @ v).abs().max()) > sim_max:
                    continue
                bo = order_old[i_old]
                if float(gain[r, c]) <= ratio * max(float(imp[r, bo]), 0.0):
                    break
                fit.pv[k, r, bo] = v
                fit.pw[k, r, bo] = s[r, c] * om[r, c]
                for st in fit.opt.states():
                    st[0][k, r, bo] = 0
                    st[1][k, r, bo] = 0
                taken.append(c)
                i_old += 1
            total += len(taken)
    after = fit.loss()
    log(f"{tag} 換向量：共 {total} 個；error_2 {[round(float(x), 6) for x in before]} → {[round(float(x), 6) for x in after]}")
    return total


@torch.no_grad()
def importance(fit, k):
    """起點 k 每個向量「拿掉後 loss 會增加多少」的二階估計 (R, B)（實測和真的拿掉差不到 0.1%）。

    拿掉向量 b：Delta_c = -w_bc p_b，L 增加 ≈ -sum_c w_bc dL/dw_bc + 2|y|^2 + 2 (y.p)^2，y = sum_c w_bc x_c。
    """
    tg = fit.tg
    U, w = fit.pv[k], fit.pw[k]
    R, B, C = w.shape
    X = tg.columns(U, w)
    A = X @ X.mT
    XT = (X @ fit.lowrank[0]) @ fit.lowrank[1] if fit.lowrank is not None else X @ tg.Ts
    Gm = tg.grad_mat(4 * (A @ X - XT)).reshape(R, C, core.N, core.N)
    Xr = X.reshape(R, C, -1)
    P = tg.sym_outer(U)
    y = w @ Xr
    Y = (Gm.reshape(R, C * core.N, core.N) @ U.transpose(-1, -2)).reshape(R, C, core.N, B)
    gw = 0.5 * torch.einsum("rcpb,rbp->rbc", Y, U)
    return 2 * (y * y).sum(-1) + 2 * ((y * P).sum(-1)) ** 2 - (w * gw).sum(-1)
