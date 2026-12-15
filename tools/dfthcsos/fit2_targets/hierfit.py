"""fit2_targets 的分層切組：大組不直接切成 R 組，而是一層一層切（9 = 3 x 3，8 = 2 x 2 x 2），每層切完先打磨再切下一層。

為什麼：bigfit.py 一次切成 R 組，歸零組外權重後 error_2 從 0.010 跳到 0.13，之後只能靠 S3 從很差的地方爬回來。
分層切時，每一層只需要把一組切成 2～3 塊，組外權重少、變形小；切完在該層的結構下打磨，再往下切。
另外分群改用「損害量」M_bk = w_bk * ||x_k||（把這個權重歸零時 X^T X 的一階變化）而不是單純的權重。

用法：
    .venv/bin/python tools/dfthcsos/fit2_targets/hierfit.py --R 9 --B 127 --C 45 --tag h9 --s1 out/fit2_targets/r9b127c45/s1.npz
    .venv/bin/python tools/dfthcsos/fit2_targets/hierfit.py --R 8 --B 127 --C 45 --tag h8          # 沒給 --s1 就自己跑 S1
    .venv/bin/python tools/dfthcsos/fit2_targets/hierfit.py --R 9 --B 127 --C 45 --tag h9 --resume s3
輸出在 out/fit2_targets/<tag>/：s1.npz、level<i>.npz（每層切完打磨後）、s3.npz、ckpt.npz、hist.jsonl。
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import bigfit
import core
import gpu_loss
import partition

log = core.log


def factors(R):
    """R 的質因數，由大到小（先切大塊）。"""
    out, p = [], 2
    while R > 1:
        while R % p == 0:
            out.append(p); R //= p
        p += 1
    return sorted(out, reverse=True)


def damage(U, W):
    """M_bk = w_bk * ||x_k||。"""
    X = W.T @ core.sym_outer(U)
    return W * np.linalg.norm(X, axis=1)[None, :]


def sublabels(M, vlab, klab, G, f, init=None, seed=0):
    """每個舊組各自雙分群成 f 塊。回傳新標籤（g*f + 子標籤）與組內比例（相對於舊組內的總量）。"""
    nv, nk = np.empty_like(vlab), np.empty_like(klab)
    inside = total = 0.0
    for g in range(G):
        vi, ki = np.where(vlab == g)[0], np.where(klab == g)[0]
        sub = M[np.ix_(vi, ki)]
        ini = None if init is None else (init[0][vi] - g * f, init[1][ki] - g * f)
        sv, sk, _ = partition.cocluster(sub, f, len(vi) // f, len(ki) // f, seed=seed + g, init=ini)
        nv[vi], nk[ki] = g * f + sv, g * f + sk
        inside += sub[sv[:, None] == sk[None, :]].sum(); total += sub.sum()
    return nv, nk, float(inside / max(total, 1e-300))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--R", type=int, required=True); ap.add_argument("--B", type=int, required=True)
    ap.add_argument("--C", type=int, required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--s1", type=Path, help="沿用已經跑好的大組（s1.npz）")
    ap.add_argument("--resume", choices=["s3"])
    ap.add_argument("--s1-steps", type=int, default=8000); ap.add_argument("--s1-stop", type=float, default=1e-5)
    ap.add_argument("--rounds", type=int, default=12); ap.add_argument("--round-steps", type=int, default=800)
    ap.add_argument("--mu0", type=float, default=1e-5); ap.add_argument("--mu1", type=float, default=0.02)
    ap.add_argument("--mid-steps", type=int, default=4000, help="每層切完後的打磨步數")
    ap.add_argument("--s3-steps", type=int, default=40000); ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--s3-stop", type=float, default=2e-6)
    ap.add_argument("--mode", choices=["l1", "prune"], default="l1", help="l1：組外權重加線性懲罰；prune：逐輪剪掉最小的組外權重")
    ap.add_argument("--stop-after-level", type=int, default=0, help="做完第幾層（含打磨）就停，測試用")
    ap.add_argument("--plan", type=str, help="自訂每層切幾塊，例如 3,3")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    R, B, C = args.R, args.B, args.C
    n, K = R * B, R * C
    out = core.OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    gpu_loss.setup()
    tg = core.load_target()
    loss = gpu_loss.Loss(tg)
    T = lambda a: torch.tensor(a, device=loss.device, dtype=loss.dtype)  # noqa: E731
    hist = {"shape": [R, B, C], "args": {k: str(v) for k, v in vars(args).items()}, "levels": []}

    def save_ckpt(U, W, e2, vlab, klab):
        Ub, Wb = gpu_loss.to_blocks(U, W, vlab, klab, R, B, C)
        np.savez(out / "ckpt.npz", U=Ub, W=Wb, H2_I=np.zeros((R, C)), e2=e2, shape=np.array([R, B, C]))

    if args.resume is None:
        if args.s1 is not None:
            with np.load(args.s1) as d:
                U, W = d["U"], d["W"]
            assert W.shape == (n, K)
        else:
            log(f"S1 大組 ({n} 向量, {K} 葉子)")
            cache = core.OUT / f"init_n{n}_k{K}.npy"
            if cache.exists():
                U0 = np.load(cache)
            else:
                U0 = bigfit.init_vectors(tg, n, K, seed=args.seed); np.save(cache, U0)
            W0 = 2e-3 * np.random.default_rng(args.seed).random((n, K))
            U, W, e2 = bigfit.descend(loss, U0, W0, args.s1_steps, chunk=500, tag="S1", stop=args.s1_stop)
            hist["s1_e2"] = e2
            np.savez(out / "s1.npz", U=U, W=W)
        vlab, klab, G = np.zeros(n, dtype=int), np.zeros(K, dtype=int), 1
        plan = [int(x) for x in args.plan.split(",")] if args.plan else factors(R)
        assert int(np.prod(plan)) == R
        for li, f in enumerate(plan):
            keep = (vlab[:, None] == klab[None, :]).astype(np.float64)
            nv, nk, frac = sublabels(damage(U, W), vlab, klab, G, f, seed=args.seed)
            log(f"第 {li + 1} 層：{G} 組各切 {f} 塊；起始組內比例 {frac:.4f}（亂分約 {1 / f:.3f}）")
            lev = {"factor": f, "inblock0": frac, "anneal": []}
            if args.mode == "l1":
                for t, mu in enumerate(np.geomspace(args.mu0, args.mu1, args.rounds)):
                    off = keep * (nv[:, None] != nk[None, :])
                    U, W, e2 = bigfit.descend(loss, U, W, args.round_steps, chunk=args.round_steps, keep=keep, off=off, mu=float(mu), tag="", quiet=True)
                    nv, nk, frac = sublabels(damage(U, W), vlab, klab, G, f, init=(nv, nk))
                    log(f"   第 {t + 1:2d} 輪 mu = {mu:.2e}：error_2 = {e2:.5f}，組內比例 {frac:.5f}")
                    lev["anneal"].append({"mu": float(mu), "e2": e2, "inblock": frac})
                    if frac > 1 - 1e-6:
                        break
            else:
                # 剪枝：每輪把損害量最小的一批組外權重歸零（之後不准再用），其餘照常打磨；沒有懲罰項，留下的權重不會被壓小
                for t in range(args.rounds):
                    M = damage(U, W)
                    inb = nv[:, None] == nk[None, :]
                    offm = M * (keep > 0) * (~inb)
                    vals = np.sort(offm[offm > 0])
                    if len(vals) and t < args.rounds - 1:
                        cum = np.cumsum(vals)
                        cut = vals[np.searchsorted(cum, cum[-1] / (args.rounds - t))]
                        survive = offm > cut
                    else:
                        survive = np.zeros_like(inb)
                    mask = ((keep > 0) & inb) | survive
                    U, W, e2 = bigfit.descend(loss, U, W * mask, args.round_steps, chunk=args.round_steps, keep=mask.astype(np.float64), tag="", quiet=True)
                    nv, nk, frac = sublabels(damage(U, W), vlab, klab, G, f, init=(nv, nk))
                    log(f"   第 {t + 1:2d} 輪 剪枝：留下組外權重 {int(survive.sum())} 個，error_2 = {e2:.5f}，組內比例 {frac:.5f}")
                    lev["anneal"].append({"survive": int(survive.sum()), "e2": e2, "inblock": frac})
            vlab, klab, G = nv, nk, G * f
            mask = vlab[:, None] == klab[None, :]
            W = W * mask
            lev["e2_cut"] = float(loss.e2sq(T(U), T(W))) ** 0.5
            log(f"   切完：error_2 = {lev['e2_cut']:.5f}")
            if li < len(plan) - 1 or args.stop_after_level:
                U, W, e2 = bigfit.descend(loss, U, W, args.mid_steps, chunk=1000, keep=mask.astype(np.float64), tag=f"層{li + 1}打磨", stop=1e-5)
                lev["e2_polished"] = e2
            np.savez(out / f"level{li + 1}.npz", U=U, W=W, vlab=vlab, klab=klab)
            hist["levels"].append(lev)
            if args.stop_after_level == li + 1:
                with (out / "hist.jsonl").open("a") as fh:
                    fh.write(json.dumps(hist) + "\n")
                return
        np.savez(out / "s2.npz", U=U, W=W, vlab=vlab, klab=klab)
    src = out / "s3.npz" if (args.resume == "s3" and (out / "s3.npz").exists()) else out / "s2.npz"
    with np.load(src) as d:
        U, W, vlab, klab = d["U"], d["W"], d["vlab"], d["klab"]
    mask = vlab[:, None] == klab[None, :]

    def save(Ux, Wx, e2):
        np.savez(out / "s3.npz", U=Ux, W=Wx, vlab=vlab, klab=klab)
        save_ckpt(Ux, Wx, e2, vlab, klab)

    _, _, best = bigfit.descend(loss, U, W * mask, args.s3_steps, chunk=args.chunk, keep=mask.astype(np.float64), tag="S3", save=save, stop=args.s3_stop)
    with np.load(out / "ckpt.npz") as d:
        check = core.error2(tg, d["U"].reshape(n, -1), d["W"])
    hist["s3_e2_fp32"] = best; hist["e2_fp64"] = check
    log(f"完成 ({R},{B},{C})：fp64 複核 error_2 = {check:.6f}；存檔 {out / 'ckpt.npz'}")
    with (out / "hist.jsonl").open("a") as f:
        f.write(json.dumps(hist) + "\n")


if __name__ == "__main__":
    main()
