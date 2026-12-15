"""GPU 版的「沒凍結的角度 + w 一起最佳化」（取代 quantize.optimize_free 的 CPU 300 步）。

函數與梯度在 GPU（torch fp32，直接算殘差，見 gpu.py），最佳化器是 scipy L-BFGS-B（w >= 0）。
角度的前置調整同 quantize.optimize_free：除以 max(振幅, pfloor)，再整體縮放到和 w 的梯度同量級。
GPU 記憶體約 0.3 GiB（T_sym 34 MB + 中間量）。
"""
import time

import numpy as np
import torch
from scipy.optimize import minimize

import gpu
import retrain

_PB = {}


def fast_decoder(tree, N=76):
    """Givens 解碼改成一次 gather + prod：每個節點的最終值是若干 cos/sin 因子的乘積
    （建立時 = sin(建立它的邊) * parent 建立時的值 * parent 在這之前出去的邊的 cos；最後再乘自己出去的邊的 cos）。"""
    E = [(int(p), int(c)) for p, c in tree]
    ne = len(E)
    out = {}
    for k, (p, c) in enumerate(E):
        out.setdefault(p, []).append(k)
    made = {c: k for k, (p, c) in enumerate(E)}
    create = {0: []}
    for k, (p, c) in enumerate(E):
        create[c] = create[p] + [ne + k] + [e for e in out.get(p, []) if e < k]  # 索引：cos 是 e，sin 是 ne+e
    lists = [create[x] + out.get(x, []) for x in range(N)]
    L = max(len(x) for x in lists)
    idx = np.full((N, L), 2 * ne, dtype=np.int64)  # 2*ne 是常數 1
    for x, l in enumerate(lists):
        idx[x, :len(l)] = l
    idx_t = torch.tensor(idx.ravel(), device="cuda")

    def decode(theta, brot):
        rad = theta * (np.pi / (1 << (brot - 1)))
        F = torch.cat([torch.cos(rad), torch.sin(rad), torch.ones_like(rad[:, :1])], dim=1)
        return F[:, idx_t].reshape(theta.shape[0], N, L).prod(dim=2)

    return decode


def problem(ref, tree):
    key = id(tree)
    if key not in _PB:
        torch.cuda.set_per_process_memory_fraction(0.03)  # 約 3.6 GiB 上限（實際用不到 0.5）
        _PB.clear()
        _PB[key] = gpu.Problem(ref, tree, device="cuda", dtype=torch.float32)
        _PB[key].decode = fast_decoder(tree)
    return _PB[key]


def make_optimizer(ref, tree, iters, log=print):
    """回傳 optimize(tr, theta, w, free, _iters, pfloor) -> (theta, w, e2)，介面同 quantize.optimize_free。"""
    pb = problem(ref, tree)

    def optimize(tr, theta, w, free, _iters, pfloor):
        nfree = int(free.sum())
        shape = w.shape
        th0 = theta.copy()
        fidx = np.flatnonzero(free.ravel())
        pre_np = 1.0 / np.maximum(retrain.amplitude(theta, tr.tree, tr.brot).ravel()[fidx], pfloor)
        th0_t = torch.tensor(th0, device="cuda", dtype=torch.float32)
        fidx_t = torch.tensor(fidx, device="cuda")

        def ev(x, scale):
            xf = torch.tensor(x[:nfree], device="cuda", dtype=torch.float32, requires_grad=True)
            wt = torch.tensor(x[nfree:].reshape(shape), device="cuda", dtype=torch.float32, requires_grad=True)
            pre_t = torch.tensor(pre_np * scale, device="cuda", dtype=torch.float32)
            th = th0_t.reshape(-1).index_add(0, fidx_t, xf * pre_t).reshape(th0.shape)
            U = pb.decode(th, tr.brot)
            loss = pb.error2sq(U, wt)
            loss.backward()
            return float(loss), xf.grad.double().cpu().numpy(), wt.grad.double().cpu().numpy().ravel()

        x0 = np.concatenate([np.zeros(nfree), w.ravel()])
        scale = 1.0
        if nfree:
            _, gx, gw = ev(x0, 1.0)
            scale = float(np.sqrt(np.mean(gw**2)) / max(np.sqrt(np.mean(gx**2)), 1e-30))

        def fun(x):
            v, gx, gw = ev(x, scale)
            return v, np.concatenate([gx, gw])

        t0 = time.time()
        res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=[(None, None)] * nfree + [(0, None)] * w.size,
                       options={"maxiter": iters, "maxcor": 50, "ftol": 0, "gtol": 1e-14})
        theta = th0.copy()
        theta.flat[fidx] += res.x[:nfree] * pre_np * scale
        w = res.x[nfree:].reshape(shape)
        e2 = float(np.sqrt(max(res.fun, 0.0)))
        log(f"      GPU L-BFGS-B：{res.nit} 步，{time.time() - t0:.0f} 秒，error_2 {e2:.6f}")
        return theta, w, e2

    return optimize


def anneal(ref, tree, brot, theta, w, period, offset, stages=10, iters=1500, mu0=0.1, grow=2.0, pfloor=0.05,
           log=print):
    """全部角度一起退火到格點：目標加 mu * sum g sin^2(pi (theta - offset) / period)。
    period = 1（一般格點）或 2（被 wire 限制奇偶的 word，offset = 指定的奇偶）。g = (振幅 * 向量權重)^2。
    回傳 (theta 連續, w, 紀錄)；之後由呼叫端捨入到各自的格點。"""
    pb = problem(ref, tree)
    shape = w.shape
    per_t = torch.tensor(period, device="cuda", dtype=torch.float32)
    off_t = torch.tensor(offset, device="cuda", dtype=torch.float32)
    hist, mu = [], None
    for st in range(stages):
        amp = retrain.amplitude(theta, tree, brot)
        g = (amp * np.sqrt(np.sum(w**2, axis=2)).reshape(-1)[:, None]) ** 2
        pre_np = 1.0 / np.maximum(amp, pfloor)
        th0 = theta.copy()
        th0_t = torch.tensor(th0, device="cuda", dtype=torch.float32)
        g_t = torch.tensor(g, device="cuda", dtype=torch.float32)

        def ev(x, scale, mu_v):
            xt = torch.tensor(x[:theta.size].reshape(theta.shape), device="cuda", dtype=torch.float32,
                              requires_grad=True)
            wt = torch.tensor(x[theta.size:].reshape(shape), device="cuda", dtype=torch.float32, requires_grad=True)
            pre_t = torch.tensor(pre_np * scale, device="cuda", dtype=torch.float32)
            th = th0_t + xt * pre_t
            U = pb.decode(th, brot)
            e2 = pb.error2sq(U, wt)
            pen = torch.sum(g_t * torch.sin(np.pi * (th - off_t) / per_t) ** 2)
            loss = e2 + mu_v * pen
            loss.backward()
            return float(loss), float(e2), float(pen), xt.grad.double().cpu().numpy().ravel(), \
                wt.grad.double().cpu().numpy().ravel()

        x0 = np.concatenate([np.zeros(theta.size), w.ravel()])
        _, e2v, penv, gx, gw = ev(x0, 1.0, 0.0)
        scale = float(np.sqrt(np.mean(gw**2)) / max(np.sqrt(np.mean(gx**2)), 1e-30))
        if mu is None:
            mu = mu0 * e2v / max(penv, 1e-30)

        def fun(x):
            v, _, _, gx, gw = ev(x, scale, mu)
            return v, np.concatenate([gx, gw])

        t0 = time.time()
        res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=[(None, None)] * theta.size + [(0, None)] * w.size,
                       options={"maxiter": iters, "maxcor": 50, "ftol": 0, "gtol": 1e-14})
        theta = th0 + res.x[:theta.size].reshape(theta.shape) * pre_np * scale
        w = res.x[theta.size:].reshape(shape)
        U = pb.decode(torch.tensor(theta, device="cuda", dtype=torch.float32), brot)
        e2c = float(torch.sqrt(pb.error2sq(U, torch.tensor(w, device="cuda", dtype=torch.float32))))
        q = offset + period * np.round((theta - offset) / period)
        Uq = pb.decode(torch.tensor(q, device="cuda", dtype=torch.float32), brot)
        e2q = float(torch.sqrt(pb.error2sq(Uq, torch.tensor(w, device="cuda", dtype=torch.float32))))
        far = float(np.mean(np.abs(theta - q) > 0.25))
        hist.append({"mu": mu, "e2_cont": e2c, "e2_rounded_w_fixed": e2q, "far": far,
                     "seconds": round(time.time() - t0)})
        log(f"   退火階段 {st + 1}：mu {mu:.3e}  連續 {e2c:.6f}  直接捨入(w 不動) {e2q:.6f}  離格點>0.25 {far:.3f}"
            f"（{res.nit} 步，{time.time() - t0:.0f} 秒）")
        mu *= grow
    return theta, w, hist
