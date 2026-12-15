"""從零開始的 dfthcsos 擬合器（fit2_targets）：先擬一個「大組」，再退火切成 R 組，最後照真正的目標打磨。

不使用公開表的向量或權重。三個階段：
  S1 大組：n = R*B 個向量、K = R*C 片葉子，任何葉子都能用任何向量（w >= 0）。
     起點：T 的前 K 個特徵方向（封閉解的葉子）各自特徵分解，依 |mu|*sqrt(lam) 挑 n 個不重複的方向。
  S2 分組退火：用雙分群把 W 切成 R 個 (B, C) 區塊（partition.py），組外權重加線性懲罰 mu，
     mu 逐輪加大、每輪重新分群，直到組外權重為 0。
  S3 打磨：只留組內權重，投影式 L-BFGS（pqn.py，整個迭代在 GPU 上）跑真正的 error_2。
存檔（out/fit2_targets/<tag>/）：s1.npz、s2.npz、ckpt.npz（U (R,B,76)、W (R,B,C)、H2_I (R,C) = 0、e2）。

用法：
    .venv/bin/python tools/dfthcsos/fit2_targets/bigfit.py --R 9 --B 127 --C 45 --tag r9b127c45
    .venv/bin/python tools/dfthcsos/fit2_targets/bigfit.py --R 9 --B 127 --C 45 --tag r9b127c45 --resume s3   # 接著打磨
GPU 記憶體 < 2 GiB。
"""

import argparse
import json
import time

import numpy as np
import torch

import core
import gpu_loss
import partition
import pqn

log = core.log


def init_vectors(tg, n, K, overlap=0.95, seed=0):
    """封閉解葉子的特徵向量，依重要度挑 n 個不重複的方向。"""
    lam, Q = tg["lam"][:K], tg["Q"][:, :K]
    mats = core.to_matrix(Q.T)  # (K, 76, 76)
    mu, E = np.linalg.eigh(mats)
    score = (np.abs(mu) * np.sqrt(lam)[:, None]).ravel()
    cand = np.swapaxes(E, 1, 2).reshape(-1, core.N)
    chosen = np.zeros((n, core.N)); m = 0
    for i in np.argsort(-score):
        v = cand[i]
        if m and np.max(np.abs(chosen[:m] @ v)) > overlap:
            continue
        chosen[m] = v; m += 1
        if m == n:
            break
    rng = np.random.default_rng(seed)
    while m < n:
        v = rng.standard_normal(core.N); chosen[m] = v / np.linalg.norm(v); m += 1
    return chosen


PRECOND_U_SCALE = 1.0  # 向量那一塊的前置條件再乘上這個倍數（pctest.py 用來試）
PRECOND_EPS = 0.01  # 曲率的下限 = 這個倍數 x 中位數


def make_precond(loss, xU, xW, keep_t, mode, extra=0):
    """L-BFGS 的前置條件（起始 Hessian 逆），變數順序 [向量 (n*76), 權重 (n*K), 其他 extra 個]。

    "diag"：葉子 k 的權重曲率約 ||x_k||^2，向量 b 的曲率約 2 sum_k w_bk^2 ||x_k||^2。
    "gram"：權重改用組內葉子 Gram 的逆（同一組的葉子都是半正定、彼此高度相關，只用對角會漏掉共同方向）。
    回傳對角張量或函數 q → H0 q。extra 個其他變數用權重曲率的中位數。
    """
    dev, dt = loss.device, loss.dtype
    n, K = xW.shape
    nu = xU.numel()
    Wm = xW if keep_t is None else xW * keep_t.double()
    X = (Wm.T.to(dt) @ loss.sym_outer(xU.to(dt))).double()
    Cg = X @ X.T  # 葉子的 Gram (K, K)
    xn2 = torch.diagonal(Cg)
    tail = torch.full((extra,), float(1 / (xn2.median() * 1.01)), device=dev, dtype=torch.float64)
    if mode == "diag" or keep_t is None:
        cw = xn2 + PRECOND_EPS * xn2.median()
        cu = 2 * (Wm ** 2) @ xn2
        cu = cu + PRECOND_EPS * cu[cu > 0].median()
        return torch.cat([(PRECOND_U_SCALE / cu)[:, None].expand(n, xU.shape[1]).reshape(-1), (1 / cw)[None, :].expand(n, K).reshape(-1), tail])
    Cb = Cg * (keep_t.double().T @ keep_t.double() > 0)  # 只留同組葉子之間的項
    Cb = Cb + 0.01 * xn2.median() * torch.eye(K, device=dev, dtype=torch.float64)
    Cinv = torch.linalg.inv(Cb)
    cu = 2 * ((Wm @ Cb) * Wm).sum(1)
    du = (1 / (cu + 0.01 * cu[cu > 0].median()))[:, None]

    def apply(q):
        return torch.cat([(q[:nu].view(n, -1) * du).reshape(-1), (q[nu:nu + n * K].view(n, K) @ Cinv).reshape(-1), q[nu + n * K:] * tail])
    return apply


def descend(loss, U, W, steps, chunk=500, keep=None, off=None, mu=0.0, tag="", save=None, history=30, stop=0.0, quiet=False, precond=None):
    """投影式 L-BFGS（pqn.py）跑 error_2^2（加上組外權重的線性懲罰 mu）。

    U (n, 76)、W (n, K) 是 numpy；keep：硬遮罩（之外固定為 0）；off：組外遮罩（加懲罰）。
    每 chunk 步把向量重新正規化、記錄、呼叫 save(U, W, e2)。stop：一段的進步小於這個值就停。
    precond："diag" = 對角前置條件（葉子 k 的權重曲率約 ||x_k||^2，向量 b 的曲率約 2 sum_k w_bk^2 ||x_k||^2）；
    "gram" = 權重改用組內葉子 Gram 的逆（要有 keep 才知道分組）。
    每段開頭重算一次。小葉子的方向曲率小，沒有前置條件時 L-BFGS 在尾段爬得很慢。
    回傳 (U, W, error_2)。
    """
    dev, dt = loss.device, loss.dtype
    n, K = W.shape
    nu = U.size
    keep_t = None if keep is None else torch.tensor(keep, device=dev, dtype=dt)
    off_t = None if off is None else torch.tensor(off, device=dev, dtype=dt)
    nonneg = torch.zeros(nu + W.size, dtype=torch.bool, device=dev)
    nonneg[nu:] = True
    state = {"f0": None}

    def make_fun(scale):
        def fun(x):
            V = (x[:nu].view(n, -1) * scale).to(dt).requires_grad_(True)
            Wt = x[nu:].view(n, K).to(dt).requires_grad_(True)
            Wm = Wt if keep_t is None else Wt * keep_t
            f = loss.e2sq(V, Wm)
            state["f0"] = float(f.detach())
            total = f if off_t is None else f + mu * (Wt * off_t).sum()
            total.backward()
            return float(total.detach()), torch.cat([V.grad.double().ravel() * scale, Wt.grad.double().ravel()])
        return fun

    xU = torch.tensor(U, device=dev, dtype=torch.float64)
    xW = torch.tensor(W if keep is None else W * keep, device=dev, dtype=torch.float64).clamp_min(0)
    # 前置調整：向量座標乘上 scale，讓向量與權重的梯度同量級
    _, g = make_fun(1.0)(torch.cat([xU.ravel(), xW.ravel()]))
    scale = float(g[nu:].pow(2).mean().sqrt() / g[:nu].pow(2).mean().sqrt().clamp_min(1e-30))
    if precond:
        scale = 1.0
    fun = make_fun(scale)
    t0, done, last, e2 = time.time(), 0, None, None
    while done < steps:
        x0 = torch.cat([(xU / scale).ravel(), xW.ravel()])
        D = make_precond(loss, xU, xW, keep_t, precond) if precond else None
        x, _ = pqn.minimize(fun, x0, nonneg, min(chunk, steps - done), history=history, precond=D)
        done += chunk
        xU = x[:nu].view(n, -1) * scale
        xU = xU / xU.norm(dim=1, keepdim=True)
        xW = x[nu:].view(n, K)
        fun(torch.cat([(xU / scale).ravel(), xW.ravel()]))
        e2 = max(state["f0"], 0.0) ** 0.5
        if not quiet:
            extra = "" if off_t is None else f"  組外權重 {float((xW * off_t).sum()):.4f} / {float(xW.sum()):.2f}"
            log(f"   {tag} {done:6d} 步：error_2 = {e2:.6f}{extra}（{time.time() - t0:.0f} 秒）")
        if save is not None:
            save(xU.cpu().numpy(), xW.cpu().numpy(), e2)
        if last is not None and last - e2 < stop:
            break
        last = e2
    return xU.cpu().numpy(), xW.cpu().numpy(), e2


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--R", type=int, required=True); ap.add_argument("--B", type=int, required=True)
    ap.add_argument("--C", type=int, required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--resume", choices=["s2", "s3"], help="從已存的階段接著跑")
    ap.add_argument("--s1-steps", type=int, default=8000)
    ap.add_argument("--rounds", type=int, default=24, help="S2 退火輪數")
    ap.add_argument("--round-steps", type=int, default=1500)
    ap.add_argument("--mu0", type=float, default=1e-5); ap.add_argument("--mu1", type=float, default=0.1)
    ap.add_argument("--s3-steps", type=int, default=40000); ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--s1-stop", type=float, default=1e-5); ap.add_argument("--s3-stop", type=float, default=2e-6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--history", type=int, default=30, help="L-BFGS 記憶的組數")
    ap.add_argument("--precond", choices=["diag", "gram"], help="S3 的前置條件（預設不用）。實測：S3 尾段用 diag 快約 17 倍；S1 從亂數起步時用了反而慢，所以只用在 S3")
    ap.add_argument("--no-anneal", action="store_true", help="對照：S1 後直接切組、歸零，不退火")
    ap.add_argument("--direct", action="store_true", help="對照：不做大組，向量依序輪流分到各組、組內亂數權重，直接 S3")
    args = ap.parse_args()
    R, B, C = args.R, args.B, args.C
    n, K = R * B, R * C
    out = core.OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    gpu_loss.setup()
    tg = core.load_target()
    loss = gpu_loss.Loss(tg)
    dev, dt = loss.device, loss.dtype
    T = lambda a: torch.tensor(a, device=dev, dtype=dt)  # noqa: E731
    hist = {"shape": [R, B, C], "args": vars(args)}

    def save_ckpt(U, W, e2, vlab, klab):
        Ub, Wb = gpu_loss.to_blocks(U, W, vlab, klab, R, B, C)
        np.savez(out / "ckpt.npz", U=Ub, W=Wb, H2_I=np.zeros((R, C)), e2=e2, shape=np.array([R, B, C]))

    if args.direct and args.resume is None:
        cache = core.OUT / f"init_n{n}_k{K}.npy"
        U0 = np.load(cache) if cache.exists() else init_vectors(tg, n, K, seed=args.seed)
        np.save(cache, U0)
        vlab, klab = np.arange(n) % R, np.arange(K) % R  # 重要度排序後輪流分
        W0 = 2e-3 * R * np.random.default_rng(args.seed).random((n, K)) * (vlab[:, None] == klab[None, :])
        np.savez(out / "s2.npz", U=U0, W=W0, vlab=vlab, klab=klab)
        args.resume = "s3"
    if args.resume is None:
        log(f"S1 大組 ({n} 向量, {K} 葉子)")
        cache = core.OUT / f"init_n{n}_k{K}.npy"
        if cache.exists():
            U0 = np.load(cache)
        else:
            U0 = init_vectors(tg, n, K, seed=args.seed); np.save(cache, U0)
        rng = np.random.default_rng(args.seed)
        W0 = 2e-3 * rng.random((n, K))
        U, Wn, e2 = descend(loss, U0, W0, args.s1_steps, chunk=500, tag="S1", stop=args.s1_stop)
        hist["s1_e2"] = e2
        np.savez(out / "s1.npz", U=U, W=Wn)
    if args.resume in (None, "s2"):
        with np.load(out / "s1.npz") as d:
            U, Wn = d["U"], d["W"]
        vlab, klab, frac = partition.cocluster(Wn, R, B, C, seed=args.seed)
        log(f"S2 起始雙分群：組內權重比例 {frac:.4f}（亂分約 {1 / R:.4f}）")
        hist["inblock0"] = frac; hist["anneal"] = []
        mus = np.geomspace(args.mu0, args.mu1, args.rounds) if not args.no_anneal else []
        for t, mu in enumerate(mus):
            off = (vlab[:, None] != klab[None, :]).astype(np.float64)
            U, Wn, e2 = descend(loss, U, Wn, args.round_steps, chunk=args.round_steps, off=off, mu=float(mu), tag=f"S2[{t}]", quiet=True)
            e2_cut = core.error2(tg, U, (Wn * (1 - off))[None]) if False else float(loss.e2sq(T(U), T(Wn * (1 - off)))) ** 0.5
            vlab, klab, frac = partition.cocluster(Wn, R, B, C, init=(vlab, klab))
            log(f"S2 第 {t + 1:2d} 輪 mu = {mu:.2e}：error_2 = {e2:.5f}，歸零組外後 {e2_cut:.5f}，組內比例 {frac:.5f}")
            hist["anneal"].append({"mu": float(mu), "e2": e2, "e2_cut": e2_cut, "inblock": frac})
            np.savez(out / "s2_partial.npz", U=U, W=Wn, vlab=vlab, klab=klab)
            if frac > 1 - 1e-6:
                break
        mask = vlab[:, None] == klab[None, :]
        Wn = Wn * mask
        hist["s2_e2_cut"] = float(loss.e2sq(T(U), T(Wn))) ** 0.5
        log(f"S2 結束：歸零組外後 error_2 = {hist['s2_e2_cut']:.5f}")
        np.savez(out / "s2.npz", U=U, W=Wn, vlab=vlab, klab=klab)
        save_ckpt(U, Wn, hist["s2_e2_cut"], vlab, klab)
    with np.load(out / "s2.npz") as d:
        U, Wn, vlab, klab = d["U"], d["W"], d["vlab"], d["klab"]
    if args.resume == "s3" and (out / "s3.npz").exists():
        with np.load(out / "s3.npz") as d:
            U, Wn = d["U"], d["W"]
    mask = vlab[:, None] == klab[None, :]

    def save(Ux, Wx, e2):
        np.savez(out / "s3.npz", U=Ux, W=Wx, vlab=vlab, klab=klab)
        save_ckpt(Ux, Wx, e2, vlab, klab)

    _, _, best = descend(loss, U, Wn * mask, args.s3_steps, chunk=args.chunk, keep=mask.astype(np.float64), tag="S3", save=save, stop=args.s3_stop, precond=args.precond, history=args.history)
    with np.load(out / "ckpt.npz") as d:
        Ub, Wb = d["U"], d["W"]
    check = core.error2(tg, Ub.reshape(n, -1), Wb)
    hist["s3_e2_fp32"] = best; hist["e2_fp64"] = check
    log(f"完成 ({R},{B},{C})：fp64 複核 error_2 = {check:.6f}；存檔 {out / 'ckpt.npz'}")
    with (out / "hist.jsonl").open("a") as f:
        f.write(json.dumps(hist) + "\n")


if __name__ == "__main__":
    main()
