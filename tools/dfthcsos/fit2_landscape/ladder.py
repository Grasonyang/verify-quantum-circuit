"""過參數化再修剪（prune ladder）：先用 2 倍的向量數擬合，再一個一個把最不重要的向量拿掉，最後在目標形狀收斂。

為什麼：診斷顯示瓶頸在向量（字典）。同樣 8,000 步，B = 127 只到 0.046，B = 190 到 0.024，B = 254 到 0.016；
直接在 B = 127 訓練會卡在 0.03 附近（向量的梯度已經很小，換任何單一向量都沒有好處）。
向量多的時候地形好走，所以先在大字典裡找到好的解，再慢慢縮小：每一輪每群只拿掉 1 個
（依「拿掉後 loss 增加多少」的二階估計挑最小的），拿掉後訓練幾百步讓其他向量補位。

多個目標形狀一起跑：全部墊成同一個大形狀 (Rmax, Bbig, Cmax)，用遮罩把不存在的群、欄固定成 0，
所以 (9,127,45)、(9,127,40)、(8,127,45)、(9,111,45) 可以放在同一個批次。

    uv run python tools/dfthcsos/fit2_landscape/ladder.py --tag L1 --targets 9,127,45 9,127,40 8,127,45 9,111,45
    uv run python tools/dfthcsos/fit2_landscape/ladder.py --tag L1 --resume        # 從最近的存檔接著跑
輸出（out/fit2_landscape/<tag>/）：log.jsonl、state.pt（接續用）、final<k>_R_B_C.npz（第 k 個目標；U、W、H2_I）。
目標可寫成 R,B,C,種子（同形狀不同起點）。
"""

import core  # 一定要最先 import：它在 numpy 載入前把 BLAS 設成單執行緒
import argparse
import json
import time

import numpy as np
import torch

import inits
import train


def pad_init(tg, target, Bbig, Rmax, Cmax, kind, seed, native=False):
    """目標 (R, B, C) 的起點，墊成 (Rmax, Bbig, Cmax)；回傳 U、w、遮罩。

    native=False：用大字典 (R, Bbig, C) 起步（之後修剪）；native=True：直接用目標自己的 B（不過參數化）。
    """
    R, Bt, C = target
    B0 = Bt if native else Bbig
    U0, w0 = inits.make(tg, kind, R, B0, C, seed)
    U = np.zeros((Rmax, Bbig, core.N))
    U[..., 0] = 1.0
    w = np.zeros((Rmax, Bbig, Cmax))
    mask = np.zeros((Rmax, Bbig, Cmax))
    U[:R, :B0], w[:R, :B0, :C], mask[:R, :B0, :C] = U0, w0, 1.0
    return U, w, mask


def save_state(path, fit, phase, step, extra):
    tmp = path.with_suffix(".tmp")
    ph = None if fit.ph is None else fit.ph.cpu()
    torch.save({"pv": fit.pv.cpu(), "pw": fit.pw.cpu(), "mask": fit.mask.cpu(), "ph": ph, "phase": phase, "step": step,
                **extra}, tmp)
    tmp.replace(path)


def start_lambda(fit, targets, args):
    """每個起點先在 CPU 上解一次 h（向量、w 固定），再打開 lambda 懲罰。"""
    import lamfit

    tgc = core.Target(device="cpu", dtype=torch.float64)
    Rmax, Cmax = fit.pw.shape[1], fit.pw.shape[3]
    hs = np.zeros((fit.K, Rmax, Cmax))
    for k, t in enumerate(targets):
        U, w = fit.numpy(k)
        hs[k, :t[0], :t[2]] = lamfit.fit_h(tgc, U[:t[0]], w[:t[0], :, :t[2]], rounds=3)
    fit.enable_lambda(hs, rho=args.lam_rho, max_pct=args.lam_max_pct)
    before = fit.loss()
    fit.project_lambda(iters=200)
    core.log(f"打開 lambda 限制（投影法，上限 +{args.lam_max_pct}%）：error_2 {[round(float(x), 5) for x in before]} → "
             f"{[round(float(x), 5) for x in fit.loss()]}，lambda_eff {[round(float(x), 4) for x in fit.last_lam['lambda_eff']]}")


def compact(fit, k, target):
    """起點 k 的解壓成目標形狀 (R, B, C)：只留遮罩還開著的向量。"""
    R, B, C = target
    U, w = fit.numpy(k)
    m = fit.mask[k].cpu().numpy()
    Uo, wo = np.zeros((R, B, core.N)), np.zeros((R, B, C))
    for r in range(R):
        act = np.where(m[r].sum(axis=1) > 0)[0]
        assert len(act) <= B, (len(act), B)
        Uo[r, :len(act)], wo[r, :len(act)] = U[r, act], w[r, act, :C]
        Uo[r, len(act):, 0] = 1.0  # 不足的位置放權重 0 的向量（不該發生）
    return Uo, wo


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--targets", nargs="+", default=["9,127,45"])
    ap.add_argument("--factor", type=float, default=2.0, help="大字典的向量數 = factor * 最大的目標 B")
    ap.add_argument("--init", default="chol")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fit-steps", type=int, default=20000, help="第 1 段：大字典擬合的步數")
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--prune-every", type=int, default=300, help="第 2 段：每輪（每群拿掉 n-per 個）之間的步數")
    ap.add_argument("--n-per", type=int, default=1)
    ap.add_argument("--squeeze", type=int, default=0,
                    help="> 0：改用「漸進擠壓」。每群同時有這麼多個最不重要的向量，權重每步乘 gamma 慢慢縮到 0，"
                         "其他向量邊訓練邊補位；縮完才真的拿掉，再補下一個進來擠。0 = 直接拿掉（每輪 n-per 個）")
    ap.add_argument("--gamma", type=float, default=0.998, help="擠壓時每步的縮小倍率")
    ap.add_argument("--sel-every", type=int, default=100, help="擠壓：每幾步重新挑一次要擠的向量")
    ap.add_argument("--polish-steps", type=int, default=100000, help="第 3 段：目標形狀的收斂步數")
    ap.add_argument("--polish-cycle", type=int, default=25000)
    ap.add_argument("--lam-rho", type=float, default=0.0,
                    help="> 0：h 一起訓練，loss 加上 lambda_eff 與 E_gap 的懲罰（只擬 error_2 的解，E_gap 只能到 4.07，"
                         "lambda_eff 高 2%；事後再壓 lambda 會讓 error_2 從 0.035 退到 0.044，所以要從頭一起訓練）")
    ap.add_argument("--lam-max-pct", type=float, default=0.2)
    ap.add_argument("--lam-after", type=int, default=5000, help="第 1 段先跑這麼多步才打開 lambda 懲罰")
    ap.add_argument("--plans", help="第 3 段每個目標各自的設定（JSON 陣列，鍵同 train.run 的 plans："
                                    "lr、beta、beta_steps、beta_pow…），用來在同一批裡比較不同排程")
    ap.add_argument("--polish-beta", type=float, default=0.0,
                    help="第 3 段每個週期開頭把加權指數拉到這個值，再在週期的前 80% 退到 0（擾動 + 重新收斂）")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lr-prune", type=float, default=5e-4)
    ap.add_argument("--lr-polish", type=float, default=5e-4)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--gib", type=float, default=3.5)
    args = ap.parse_args()

    out = core.OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "state.pt"
    core.limit_gpu(args.gib)
    tg = core.Target()
    full = [tuple(int(x) for x in t.split(",")) for t in args.targets]  # R,B,C 或 R,B,C,種子
    targets = [t[:3] for t in full]
    seeds = [t[3] if len(t) > 3 else args.seed for t in full]
    K = len(targets)
    Rmax, Bmax, Cmax = (max(t[i] for t in targets) for i in range(3))
    Bbig = int(round(args.factor * Bmax))
    logf = (out / "log.jsonl").open("a")

    def record(**kw):
        logf.write(json.dumps(kw) + "\n")
        logf.flush()

    def save_finals(fit, suffix=""):
        e2 = fit.loss()
        for k, t in enumerate(targets):
            if int((fit.mask[k].sum(-1) > 0).sum(-1).max()) <= t[1]:
                U, w = compact(fit, k, t)
                hk = None if fit.ph is None else fit.ph[k, :t[0], :t[2]].double().cpu().numpy()
                core.save_ckpt(out / f"final{k}_{t[0]}_{t[1]}_{t[2]}{suffix}.npz", U, w, hk, e2=float(e2[k]))

    phase, step0 = 1, 0
    if args.resume and state_path.exists():
        st = torch.load(state_path)
        fit = train.Fit(tg, st["pv"].numpy(), st["pw"].numpy())
        fit.mask = st["mask"].to(fit.pw.device)
        phase, step0 = st["phase"], st["step"]
        if st.get("ph") is not None and args.lam_rho > 0:
            fit.enable_lambda(st["ph"].numpy(), rho=args.lam_rho, max_pct=args.lam_max_pct)
        core.log(f"接續：第 {phase} 段，第 {step0} 步")
    else:
        parts = [pad_init(tg, t, Bbig, Rmax, Cmax, args.init, sd, native=args.factor == 1.0)
                 for t, sd in zip(targets, seeds)]
        fit = train.Fit(tg, np.stack([p[0] for p in parts]), np.stack([p[1] for p in parts]))
        fit.mask = torch.tensor(np.stack([p[2] for p in parts]), device=fit.pw.device, dtype=fit.pw.dtype)
    core.log(f"目標 {targets}，大字典 B = {Bbig}，起點 error_2 = {[round(float(x), 4) for x in fit.loss()]}")
    t0 = time.time()

    def active_counts():
        return (fit.mask.sum(-1) > 0).sum(-1)  # (K, R)

    # ---- 第 1 段：大字典擬合（加權指數 beta 退到 0）----
    if phase == 1:
        n1 = min(args.lam_after, args.fit_steps) if args.lam_rho > 0 else args.fit_steps
        hist = train.run(fit, n1, args.lr, args.lr, eval_every=args.eval_every, tag=f"{args.tag}/fit",
                         beta0=args.beta, beta_steps=int(0.6 * n1), lr_min=0.3 if n1 < args.fit_steps else 0.02)
        if n1 < args.fit_steps:
            start_lambda(fit, targets, args)
            fit.opt.reset()
            n2 = args.fit_steps - n1
            hist += train.run(fit, n2, args.lr, args.lr, eval_every=args.eval_every, tag=f"{args.tag}/fit+lam",
                              beta0=0.6 * args.beta, beta_steps=int(0.6 * n2))
        for rec in hist:
            record(phase=1, **rec)
        phase, step0 = 2, 0
        save_state(state_path, fit, phase, step0, {})
        save_finals(fit)

    # ---- 第 2 段（漸進擠壓版）----
    if phase == 2 and args.squeeze > 0:
        S = torch.zeros(fit.mask.shape[:3], dtype=torch.bool, device=fit.pw.device)  # 正在被擠的向量
        # 範數上限：選中時 = 當時的範數，之後每步乘 gamma。只乘 gamma 不設上限的話 Adam 會把權重推回來（實測 9,000 步一個都擠不掉）
        cap = torch.zeros(fit.mask.shape[:3], device=fit.pw.device, dtype=fit.pw.dtype)
        fit.opt.reset()
        fit.beta = 0.0
        it = step0
        while True:
            if it % args.sel_every == 0:
                with torch.no_grad():
                    act = fit.mask.sum(-1) > 0  # (K, R, B)
                    nrm = fit.pw.norm(dim=-1)
                    ref_n = (nrm * (act & ~S)).sum(-1) / (act & ~S).sum(-1).clamp_min(1)  # 沒被擠的向量的平均權重範數
                    gone = S & act & (cap < 1e-3 * ref_n[..., None])
                    if gone.any():  # 縮完了：真的拿掉
                        fit.mask[gone] = 0
                        fit.pw[gone] = 0
                        S &= ~gone
                        act = fit.mask.sum(-1) > 0
                    cnt = act.sum(-1)
                    busy = False
                    for k, t in enumerate(targets):
                        need = [(r, min(args.squeeze, int(cnt[k, r]) - t[1]) - int((S[k, r] & act[k, r]).sum()))
                                for r in range(t[0])]
                        if any(int(cnt[k, r]) > t[1] for r in range(t[0])):
                            busy = True
                        if any(n > 0 for _, n in need):
                            imp = train.importance(fit, k)
                            imp[~act[k] | S[k]] = float("inf")
                            for r, n in need:
                                if n > 0:
                                    pick = torch.argsort(imp[r])[:n]
                                    S[k, r, pick] = True
                                    cap[k, r, pick] = nrm[k, r, pick]
                    if not busy:
                        break
                if it % (10 * args.sel_every) == 0:
                    e2 = fit.loss()
                    core.log(f"{args.tag}/squeeze {it:7d} B = {[int(cnt[k, 0]) for k in range(K)]} e2 "
                             + " ".join(f"{float(x):.5f}" for x in e2) + f"（{time.time() - t0:.0f} 秒）")
                    record(phase=2, step=it, B=[int(cnt[k, 0]) for k in range(K)], e2=[float(x) for x in e2])
                    save_state(state_path, fit, 2, it, {})
            fit.step(args.lr_prune, args.lr_prune)
            with torch.no_grad():
                cap *= args.gamma
                nrm_now = fit.pw.norm(dim=-1)
                over = S & (nrm_now > cap)
                fit.pw[over] *= (cap[over] / nrm_now[over])[:, None]
            it += 1
        phase, step0 = 3, 0
        save_state(state_path, fit, phase, step0, {})
        save_finals(fit, "_pruned")

    # ---- 第 2 段：修剪到各自的目標 B ----
    if phase == 2:
        rnd = step0
        while True:
            cnt = active_counts()
            todo = [(k, r) for k, t in enumerate(targets) for r in range(t[0]) if int(cnt[k, r]) > t[1]]
            if not todo:
                break
            with torch.no_grad():
                for k in sorted({k for k, _ in todo}):
                    imp = train.importance(fit, k)
                    imp[fit.mask[k].sum(-1) == 0] = float("inf")
                    for r in [r for kk, r in todo if kk == k]:
                        n = min(args.n_per, int(cnt[k, r]) - targets[k][1])
                        drop = torch.argsort(imp[r])[:n]
                        fit.mask[k, r, drop] = 0
                        fit.pw[k, r, drop] = 0
            fit.opt.reset()
            fit.beta = 0.0
            for _ in range(args.prune_every):
                fit.step(args.lr_prune, args.lr_prune)
            rnd += 1
            if rnd % 5 == 0:
                e2 = fit.loss()
                cnt = active_counts()
                core.log(f"{args.tag}/prune 第 {rnd} 輪 B = {[int(cnt[k, 0]) for k in range(K)]} e2 "
                         + " ".join(f"{float(x):.5f}" for x in e2) + f"（{time.time() - t0:.0f} 秒）")
                record(phase=2, round=rnd, B=[int(cnt[k, 0]) for k in range(K)], e2=[float(x) for x in e2])
                save_state(state_path, fit, 2, rnd, {})
        phase, step0 = 3, 0
        save_state(state_path, fit, phase, step0, {})
        save_finals(fit, "_pruned")

    # ---- 第 3 段：壓成目標形狀後收斂（餘弦 + 暖重啟，每個週期重設 Adam）----
    if Bbig != Bmax:  # 有修剪過才需要壓縮；沒有過參數化時沿用同一個狀態（h 也留著）
        Us, ws, ms = [], [], []
        for k, t in enumerate(targets):
            U, w = compact(fit, k, t)
            Up, wp, mp = np.zeros((Rmax, Bmax, core.N)), np.zeros((Rmax, Bmax, Cmax)), np.zeros((Rmax, Bmax, Cmax))
            Up[..., 0] = 1.0
            Up[:t[0], :t[1]], wp[:t[0], :t[1], :t[2]], mp[:t[0], :t[1], :t[2]] = U, w, 1.0
            Us.append(Up), ws.append(wp), ms.append(mp)
        fit = train.Fit(tg, np.stack(Us), np.stack(ws))
        fit.mask = torch.tensor(np.stack(ms), device=fit.pw.device, dtype=fit.pw.dtype)
    if args.lam_rho > 0 and fit.ph is None:
        start_lambda(fit, targets, args)
    core.log(f"第 3 段起點 error_2 = {[round(float(x), 5) for x in fit.loss()]}")
    done = step0
    best_path = out / "best.json"  # 每個目標目前最好的 error_2（週期結尾有時會比上一個週期差，只在變好時覆蓋 final 檔）
    best = json.loads(best_path.read_text()) if best_path.exists() else [float("inf")] * K
    while done < args.polish_steps:
        n = min(args.polish_cycle, args.polish_steps - done)
        fit.opt.reset()
        hist = train.run(fit, n, args.lr_polish, args.lr_polish, eval_every=args.eval_every, tag=f"{args.tag}/polish{done}",
                         beta0=args.polish_beta, beta_steps=int(0.8 * n) if args.polish_beta > 0 else 0,
                         plans=json.loads(args.plans) if args.plans else None)
        for rec in hist:
            record(phase=3, base=done, **rec)
        done += n
        save_state(state_path, fit, 3, done, {})
        e2 = fit.loss()
        for k, t in enumerate(targets):
            if float(e2[k]) < best[k]:
                best[k] = float(e2[k])
                U, w = fit.numpy(k)
                hk = None if fit.ph is None else fit.ph[k, :t[0], :t[2]].double().cpu().numpy()
                core.save_ckpt(out / f"final{k}_{t[0]}_{t[1]}_{t[2]}.npz", U[:t[0], :t[1]], w[:t[0], :t[1], :t[2]], hk,
                               e2=float(e2[k]), steps=done)
        best_path.write_text(json.dumps(best))
        core.log(f"{args.tag} 第 3 段 {done} 步：各目標最佳 error_2 = {[round(b, 6) for b in best]}")
        record(phase=3, done=done, best=best)
    core.log("完成：" + "  ".join(f"{t} {float(x):.6f}" for t, x in zip(targets, fit.loss())))


if __name__ == "__main__":
    main()
