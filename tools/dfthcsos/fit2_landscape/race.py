"""多起點競賽：幾種起點 × 幾個種子一起放進批次，同一個最佳化設定跑同樣步數，看誰降得快。

    uv run python tools/dfthcsos/fit2_landscape/race.py --tag r1 --inits df random local --seeds 2 --steps 20000
    uv run python tools/dfthcsos/fit2_landscape/race.py --tag r2 --start out/fit2_landscape/r1_best.npz --steps 100000
輸出：out/fit2_landscape/<tag>.jsonl（歷史）、<tag>_best.npz（最好的一個，U、W、H2_I）、<tag>_all.npz（每個起點的終點）。
"""

import core  # 一定要最先 import：它在 numpy 載入前把 BLAS 設成單執行緒
import argparse
import json

import numpy as np
import torch

import inits
import train


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--shape", type=int, nargs=3, default=[9, 127, 45])
    ap.add_argument("--inits", nargs="+", default=["df"])
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--start", help="接續的 npz（U、W）；給了就不用 --inits")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr-v", type=float, default=2e-3)
    ap.add_argument("--lr-w", type=float, default=2e-3)
    ap.add_argument("--lr-min", type=float, default=0.02)
    ap.add_argument("--cycle", type=int)
    ap.add_argument("--mult", type=float, default=1.0)
    ap.add_argument("--precond", type=float, default=0.0)
    ap.add_argument("--vec", default="free", choices=["free", "givens"])
    ap.add_argument("--wpar", default="clamp", choices=["clamp", "abs", "square", "signed"])
    ap.add_argument("--halve-at", type=int, nargs="*", default=[])
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--gib", type=float, default=3.5)
    ap.add_argument("--lam-rho", type=float, default=0.0, help="> 0：一起訓練 h，加上 lambda_eff 與 E_gap 的懲罰")
    ap.add_argument("--lam-penalty", action="store_true", help="lambda 用懲罰項（預設用投影）")
    ap.add_argument("--lam-max-pct", type=float, default=0.2, help="lambda_eff 允許比目前提交高幾 %")
    ap.add_argument("--swap-every", type=int, default=0, help="每幾步做一次換向量（0 = 不做）")
    ap.add_argument("--n-swap", type=int, default=6, help="每群每次最多換幾個")
    ap.add_argument("--swap-ratio", type=float, default=1.5, help="預估收益要大於預估損失的幾倍才換")
    ap.add_argument("--swap-until", type=int, help="這一步之後不再換（留時間收斂）")
    ap.add_argument("--variants", help="每個起點不同的設定，分號分隔，例如 'beta=0.5,beta_steps=6000;lr=0.5;beta=0.3,beta_steps=3000,beta_cycle=3000'；"
                    "配 --start 時同一個起點複製成每個設定一份")
    ap.add_argument("--beta", type=float, default=0.0, help="加權 loss 的起始指數（0 = 不加權）")
    ap.add_argument("--beta-steps", type=int, default=0, help="beta 在這麼多步內退到 0")
    ap.add_argument("--beta-pow", type=float, default=1.0)
    ap.add_argument("--delta", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=600, help="梯度裡 T 用前幾個特徵對近似（0 = 完整的 T）")
    args = ap.parse_args()

    core.limit_gpu(args.gib)
    tg = core.Target(dtype=getattr(torch, args.dtype))
    R, B, C = args.shape
    names, Us, ws = [], [], []
    if args.start:
        U, w, _ = core.load_ckpt(args.start)
        names, Us, ws = [args.start], [U], [w]
    else:
        for kind in args.inits:
            for seed in range(args.seeds):
                U, w = inits.make(tg, kind, R, B, C, seed)
                names.append(f"{kind}{seed}")
                Us.append(U)
                ws.append(w)
    plans = None
    if args.variants:
        plans = [{k: float(v) for k, v in (kv.split("=") for kv in var.split(",") if kv)} for var in args.variants.split(";")]
        if len(Us) == 1:
            names = [f"{names[0]}|{var}" for var in args.variants.split(";")]
            Us, ws = Us * len(plans), ws * len(plans)
        assert len(plans) == len(Us), "variants 的數目要等於起點數"
    tree = core.load_public()["tree"] if args.vec == "givens" else None
    fit = train.Fit(tg, np.stack(Us), np.stack(ws), vec=args.vec, wpar=args.wpar, precond=args.precond, tree=tree,
                    betas=(args.beta1, args.beta2), rank=args.rank)
    fit.delta = args.delta
    if args.lam_rho > 0:  # > 0 就打開 lambda 限制（投影法時數值本身不用）
        import lamfit
        tgc = core.Target(device="cpu", dtype=torch.float64)
        hs = np.stack([lamfit.fit_h(tgc, U, w) for U, w in zip(Us, ws)])
        fit.enable_lambda(hs, rho=args.lam_rho, max_pct=args.lam_max_pct, project=not args.lam_penalty)
        if not args.lam_penalty:
            fit.project_lambda(iters=200)  # 先一口氣投影到限制面上
            core.log("投影後 error_2：" + " ".join(f"{float(e):.5f}" for e in fit.loss())
                     + f"  lambda_eff {[round(float(x), 4) for x in fit.last_lam['lambda_eff']]}")
    e0 = fit.loss()
    core.log("起點 error_2：" + "  ".join(f"{n} {float(e):.4f}" for n, e in zip(names, e0)))
    out = core.OUT
    hist = train.run(fit, args.steps, args.lr_v, args.lr_w, cycle=args.cycle, lr_min=args.lr_min, mult=args.mult,
                     eval_every=args.eval_every, halve_at=set(args.halve_at), tag=args.tag,
                     ckpt=out / f"{args.tag}_best.npz", beta0=args.beta, beta_steps=args.beta_steps,
                     beta_pow=args.beta_pow, swap_every=args.swap_every, n_swap=args.n_swap,
                     swap_ratio=args.swap_ratio, swap_until=args.swap_until, plans=plans)
    with (out / f"{args.tag}.jsonl").open("w") as f:
        f.write(json.dumps({"args": vars(args), "names": names}) + "\n")
        for rec in hist:
            f.write(json.dumps(rec) + "\n")
    e2 = fit.loss()
    U, w = fit.U().detach().double().cpu().numpy(), fit.w().detach().double().cpu().numpy()
    extra = {} if fit.ph is None else {"H2_I": -fit.ph.detach().double().cpu().numpy()}
    np.savez(out / f"{args.tag}_all.npz", U=U, W=w, e2=e2.cpu().numpy(), names=np.array([names[i] for i in fit.ids]),
             **extra)
    core.log("終點：" + "  ".join(f"{names[i]} {float(e):.6f}" for i, e in zip(fit.ids, e2)))


if __name__ == "__main__":
    main()
