"""角度空間的逐步凍結，最佳化器整個搬到 GPU（torch L-BFGS，緊湊表示式，同 fit2_structured/pqn.py 的 run_compact）。

和 gqat.py（scipy L-BFGS-B，每步約 120 ms，大半是 CPU 與同步）相比，每步只有幾次 GPU 運算。
變數：z（每個角度，theta = theta_0 + z * pre，pre = scale / max(振幅, pfloor)）與 w >= 0（投影）。
凍結的角度梯度歸零，所以永遠不動。

make_optimizer(ref, tree, iters) 的回傳介面同 quantize.optimize_free，可直接給 squant.freeze_c 用。
"""
import time

import numpy as np
import torch

import gqat
import retrain


def lbfgs(fg, x, isW, iters, m=30):
    """投影 L-BFGS（w >= 0），fg(x) -> (f, g)，x、g 是 fp64 的 GPU 向量。回傳 x、f、步數。"""
    dev = x.device
    n = x.numel()
    f, g = fg(x)
    S = torch.zeros(m, n, device=dev, dtype=torch.float64)
    Y = torch.zeros(m, n, device=dev, dtype=torch.float64)
    SY, YY = np.zeros((m, m)), np.zeros((m, m))
    order = []
    gamma = 1.0 / max(float(g.norm()), 1e-30)
    fails, k = 0, 0
    for k in range(1, iters + 1):
        free = ~isW | (x > 0) | (g < 0)
        q = g * free
        r = gamma * q
        if order:
            o = np.array(order)
            ab = torch.stack([S @ q, Y @ r]).cpu().numpy()
            a, b = ab[0][o], ab[1][o]
            Rm = np.triu(SY[np.ix_(o, o)])
            Dm = np.diag(np.diag(Rm))
            Ria = np.linalg.solve(Rm, a)
            p1 = np.linalg.solve(Rm.T, (Dm + gamma * YY[np.ix_(o, o)]) @ Ria - b)
            pf = np.zeros((2, m))
            pf[0, o], pf[1, o] = p1, -Ria
            pf = torch.tensor(pf, device=dev)
            r = r + pf[0] @ S + gamma * (pf[1] @ Y)
        d = -r * free
        if float(g @ d) >= 0:
            order, d = [], -gamma * g * free
        step, ok = 1.0, False
        for _ in range(25):
            x2 = torch.where(isW, (x + step * d).clamp_min(0), x + step * d)
            f2, g2 = fg(x2)
            if f2 < f and f2 <= f + 1e-4 * float(g @ (x2 - x)):
                ok = True
                break
            step *= 0.5
        if not ok:
            fails += 1
            if not order or fails > 3:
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
            o = np.array(order)
            cols = torch.stack([S @ y_, Y @ s_, Y @ y_]).cpu().numpy()[:, o]
            SY[o, row], SY[row, o], YY[o, row], YY[row, o] = cols[0], cols[1], cols[2], cols[2]
            gamma = sy / float(y_ @ y_)
        x, f, g = x2, f2, g2
    return x, f, k


def make_optimizer(ref, tree, iters, log=print):
    pb = gqat.problem(ref, tree)

    def optimize(tr, theta, w, free, _iters, pfloor):
        shape, nth = w.shape, theta.size
        amp = retrain.amplitude(theta, tr.tree, tr.brot)
        pre = torch.tensor(1.0 / np.maximum(amp, pfloor), device="cuda", dtype=torch.float32)
        th0 = torch.tensor(theta, device="cuda", dtype=torch.float32)
        mask = torch.tensor(free.astype(np.float64).ravel(), device="cuda", dtype=torch.float64)
        sc = [1.0]

        def fg(x):
            z = x[:nth].reshape(theta.shape).float().requires_grad_(True)
            wt = x[nth:].reshape(shape).float().requires_grad_(True)
            U = pb.decode(th0 + z * pre * sc[0], tr.brot)
            loss = pb.error2sq(U, wt)
            loss.backward()
            g = torch.cat([z.grad.reshape(-1).double() * mask, wt.grad.reshape(-1).double()])
            return float(loss), g

        x0 = torch.cat([torch.zeros(nth, device="cuda", dtype=torch.float64),
                        torch.tensor(w.ravel(), device="cuda", dtype=torch.float64)])
        _, g0 = fg(x0)
        gz, gw = g0[:nth], g0[nth:]
        nz = float((gz != 0).sum())
        if nz > 0:
            sc[0] = float(gw.square().mean().sqrt() / max(float(gz.square().sum().sqrt()) / np.sqrt(nz), 1e-30))
        isW = torch.zeros(x0.numel(), dtype=torch.bool, device="cuda")
        isW[nth:] = True
        t0 = time.time()
        x, f, k = lbfgs(fg, x0, isW, iters)
        z = (x[:nth].reshape(theta.shape).float() * pre * sc[0]).double().cpu().numpy()
        theta = theta + z * free
        w = x[nth:].reshape(shape).cpu().numpy()
        e2 = float(np.sqrt(max(f, 0.0)))
        log(f"      torch L-BFGS：{k} 步，{time.time() - t0:.0f} 秒，error_2 {e2:.6f}")
        return theta, w, e2

    return optimize


def anneal(ref, tree, brot, theta, w, period, offset, stages=10, iters=3000, mu0=0.1, grow=2.0, pfloor=0.05,
           log=print):
    """全部角度一起退火到格點（同 gqat.anneal，最佳化器換成 GPU torch L-BFGS）。
    目標 = error_2^2 + mu * sum g sin^2(pi (theta - offset) / period)，g = (振幅 * 向量權重)^2，mu 每階段乘 grow。"""
    pb = gqat.problem(ref, tree)
    shape, nth = w.shape, theta.size
    per = torch.tensor(period, device="cuda", dtype=torch.float32)
    off = torch.tensor(offset, device="cuda", dtype=torch.float32)
    hist, mu = [], None
    for st in range(stages):
        amp = retrain.amplitude(theta, tree, brot)
        g = torch.tensor((amp * np.sqrt(np.sum(w**2, axis=2)).reshape(-1)[:, None]) ** 2, device="cuda",
                         dtype=torch.float32)
        pre = torch.tensor(1.0 / np.maximum(amp, pfloor), device="cuda", dtype=torch.float32)
        th0 = torch.tensor(theta, device="cuda", dtype=torch.float32)
        sc, mu_v = [1.0], [0.0]
        parts = {}

        def fg(x):
            z = x[:nth].reshape(theta.shape).float().requires_grad_(True)
            wt = x[nth:].reshape(shape).float().requires_grad_(True)
            th = th0 + z * pre * sc[0]
            e2 = pb.error2sq(pb.decode(th, brot), wt)
            pen = torch.sum(g * torch.sin(np.pi * (th - off) / per) ** 2)
            loss = e2 + mu_v[0] * pen
            loss.backward()
            parts["e2"], parts["pen"] = float(e2), float(pen)
            return float(loss), torch.cat([z.grad.reshape(-1).double(), wt.grad.reshape(-1).double()])

        x0 = torch.cat([torch.zeros(nth, device="cuda", dtype=torch.float64),
                        torch.tensor(w.ravel(), device="cuda", dtype=torch.float64)])
        _, g0 = fg(x0)
        sc[0] = float(g0[nth:].square().mean().sqrt() / max(float(g0[:nth].square().mean().sqrt()), 1e-30))
        if mu is None:
            mu = mu0 * parts["e2"] / max(parts["pen"], 1e-30)
        mu_v[0] = mu
        isW = torch.zeros(x0.numel(), dtype=torch.bool, device="cuda")
        isW[nth:] = True
        t0 = time.time()
        x, f, k = lbfgs(fg, x0, isW, iters)
        theta = theta + (x[:nth].reshape(theta.shape).float() * pre * sc[0]).double().cpu().numpy()
        w = x[nth:].reshape(shape).cpu().numpy()
        q = offset + period * np.round((theta - offset) / period)
        wt = torch.tensor(w, device="cuda", dtype=torch.float32)
        e2c = float(torch.sqrt(pb.error2sq(pb.decode(torch.tensor(theta, device="cuda", dtype=torch.float32), brot), wt)))
        e2q = float(torch.sqrt(pb.error2sq(pb.decode(torch.tensor(q, device="cuda", dtype=torch.float32), brot), wt)))
        far = float(np.mean(np.abs(theta - q) > 0.25))
        hist.append({"mu": mu, "e2_cont": e2c, "e2_rounded_w_fixed": e2q, "far": far, "steps": k,
                     "seconds": round(time.time() - t0)})
        log(f"   退火 {st + 1}：mu {mu:.3e}  連續 {e2c:.6f}  直接捨入(w 不動) {e2q:.6f}  離格點>0.25 {far:.3f}"
            f"（{k} 步，{time.time() - t0:.0f} 秒）")
        mu *= grow
    return theta, w, hist
