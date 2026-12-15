"""fit2_targets 的第二種分組法：大組只用 n' 個「共用」向量（n' 比 R*B 小很多），各組從裡面挑 B 個，可以重複。

為什麼：公開解裡不同組的向量大量相似（每個向量在別組幾乎都有分身）。bigfit.py 的大組有 R*B 個
互不相同的向量，切組時每個向量只能歸一組，葉子需要的其他向量就沒了，退火要付很大的代價。
這裡大組只給 n' 個向量，切組時每組拿自己用量最大的 B 個（同一個向量可以被好幾組拿），
退火只懲罰「葉子用到自己組沒拿的向量」，最後每組各拿一份副本、解開綁定再打磨（S3）。

用法：
    .venv/bin/python tools/dfthcsos/fit2_targets/tiedfit.py --R 9 --B 127 --C 45 --nbig 381 --tag t381
輸出在 out/fit2_targets/<tag>/（s1.npz、s2.npz、s3.npz、ckpt.npz、hist.jsonl），格式同 bigfit.py。
"""

import argparse
import json

import numpy as np
import torch

import bigfit
import core
import gpu_loss
import partition

log = core.log


def untie(U, W, klab, sets, R, B, C):
    """共用向量 → 每組一份副本。回傳標準排列的 (U (R*B,76), W (R*B, R*C) 只有組內非零)。"""
    Ub = np.zeros((R * B, U.shape[1])); Wb = np.zeros((R * B, R * C))
    for r in range(R):
        vi, ki = np.where(sets[:, r])[0], np.where(klab == r)[0]
        Ub[r * B:(r + 1) * B] = U[vi]
        Wb[r * B:(r + 1) * B, r * C:(r + 1) * C] = W[np.ix_(vi, ki)]
    return Ub, Wb


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--R", type=int, required=True); ap.add_argument("--B", type=int, required=True)
    ap.add_argument("--C", type=int, required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--nbig", type=int, required=True, help="大組的共用向量數 n'")
    ap.add_argument("--resume", choices=["s2", "s3"])
    ap.add_argument("--s1-steps", type=int, default=8000); ap.add_argument("--s1-stop", type=float, default=1e-5)
    ap.add_argument("--rounds", type=int, default=16); ap.add_argument("--round-steps", type=int, default=1000)
    ap.add_argument("--mu0", type=float, default=1e-5); ap.add_argument("--mu1", type=float, default=0.05)
    ap.add_argument("--s3-steps", type=int, default=40000); ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--s3-stop", type=float, default=2e-6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    R, B, C, n = args.R, args.B, args.C, args.nbig
    K = R * C
    out = core.OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    gpu_loss.setup()
    tg = core.load_target()
    loss = gpu_loss.Loss(tg)
    T = lambda a: torch.tensor(a, device=loss.device, dtype=loss.dtype)  # noqa: E731
    hist = {"shape": [R, B, C], "args": vars(args)}
    mask = gpu_loss.block_mask(R, B, C)

    def save_ckpt(U, W, e2):
        Ub = U.reshape(R, B, -1)
        Wb = np.stack([W[r * B:(r + 1) * B, r * C:(r + 1) * C] for r in range(R)])
        np.savez(out / "ckpt.npz", U=Ub, W=Wb, H2_I=np.zeros((R, C)), e2=e2, shape=np.array([R, B, C]))

    if args.resume is None:
        log(f"S1 大組（共用 {n} 向量, {K} 葉子）")
        cache = core.OUT / f"init_n{n}_k{K}.npy"
        if cache.exists():
            U0 = np.load(cache)
        else:
            U0 = bigfit.init_vectors(tg, n, K, seed=args.seed); np.save(cache, U0)
        W0 = 2e-3 * (R * B / n) * np.random.default_rng(args.seed).random((n, K))
        U, W, e2 = bigfit.descend(loss, U0, W0, args.s1_steps, chunk=500, tag="S1", stop=args.s1_stop)
        hist["s1_e2"] = e2
        np.savez(out / "s1.npz", U=U, W=W)
    if args.resume in (None, "s2"):
        with np.load(out / "s1.npz") as d:
            U, W = d["U"], d["W"]
        klab, sets, cov = partition.leaf_cluster(W, R, B, C, seed=args.seed)
        log(f"S2 起始分組：涵蓋比例 {cov:.4f}；向量被幾組挑到的分佈 {np.bincount(sets.sum(1), minlength=R + 1).tolist()}")
        hist["cover0"] = cov; hist["anneal"] = []
        for t, mu in enumerate(np.geomspace(args.mu0, args.mu1, args.rounds)):
            off = (~sets[:, klab]).astype(np.float64)
            U, W, e2 = bigfit.descend(loss, U, W, args.round_steps, chunk=args.round_steps, off=off, mu=float(mu), tag=f"S2[{t}]", quiet=True)
            e2_cut = float(loss.e2sq(T(U), T(W * (1 - off)))) ** 0.5
            klab, sets, cov = partition.leaf_cluster(W, R, B, C, init=klab)
            log(f"S2 第 {t + 1:2d} 輪 mu = {mu:.2e}：error_2 = {e2:.5f}，歸零組外後 {e2_cut:.5f}，涵蓋比例 {cov:.5f}")
            hist["anneal"].append({"mu": float(mu), "e2": e2, "e2_cut": e2_cut, "cover": cov})
            if cov > 1 - 1e-6:
                break
        Ub, Wb = untie(U, W, klab, sets, R, B, C)
        hist["s2_e2_cut"] = float(loss.e2sq(T(Ub), T(Wb))) ** 0.5
        hist["set_multiplicity"] = np.bincount(sets.sum(1), minlength=R + 1).tolist()
        log(f"S2 結束：解開綁定後 error_2 = {hist['s2_e2_cut']:.5f}；向量被幾組挑到 {hist['set_multiplicity']}")
        np.savez(out / "s2.npz", U=Ub, W=Wb)
        save_ckpt(Ub, Wb, hist["s2_e2_cut"])
    src = out / "s3.npz" if (args.resume == "s3" and (out / "s3.npz").exists()) else out / "s2.npz"
    with np.load(src) as d:
        Ub, Wb = d["U"], d["W"]

    def save(Ux, Wx, e2):
        np.savez(out / "s3.npz", U=Ux, W=Wx)
        save_ckpt(Ux, Wx, e2)

    # 副本完全相同時梯度也相同，解不開：加一點點亂數
    rng = np.random.default_rng(args.seed + 1)
    Ub = Ub + 1e-3 * rng.standard_normal(Ub.shape)
    Ub /= np.linalg.norm(Ub, axis=1, keepdims=True)
    _, _, best = bigfit.descend(loss, Ub, Wb * mask, args.s3_steps, chunk=args.chunk, keep=mask.astype(np.float64), tag="S3", save=save, stop=args.s3_stop)
    with np.load(out / "ckpt.npz") as d:
        check = core.error2(tg, d["U"].reshape(R * B, -1), d["W"])
    hist["s3_e2_fp32"] = best; hist["e2_fp64"] = check
    log(f"完成 ({R},{B},{C})：fp64 複核 error_2 = {check:.6f}；存檔 {out / 'ckpt.npz'}")
    with (out / "hist.jsonl").open("a") as f:
        f.write(json.dumps(hist) + "\n")


if __name__ == "__main__":
    main()
