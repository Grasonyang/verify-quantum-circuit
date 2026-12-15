"""診斷一組解停在哪裡：結構統計、梯度、權重是否貼住 w >= 0、自由核心下限、殘差落在 T 的哪些特徵方向。

    uv run python tools/dfthcsos/fit2_landscape/diag.py out/gpu44/r12b95c34.npz out/fit2_landscape/A0_all.npz --public
輸入 npz 可以是本目錄的格式（U、W）、race.py 的 *_all.npz（多個起點）或 gpu_train.py 的格式（theta、w）。
結果附加到 out/fit2_landscape/diag.jsonl。

自由核心下限：向量固定，每群的核心 G_r 改成任意對稱矩陣（不限秩、不限正負），
逐群精確最小平方解（G_r = M^-1 P R P^T M^-1）。這是「這組向量最好能到多少」的下限：
  下限 ≈ 目前的 error_2 → 瓶頸在向量（字典）；下限遠低於目前 → 瓶頸在權重（秩或非負）。
"""

import core  # 一定要最先 import：它在 numpy 載入前把 BLAS 設成單執行緒
import argparse
import json
import sys

import numpy as np
import torch

import control
import train


def load_any(path, tree):
    """回傳 [(名稱, U (R,B,76), w (R,B,C))]。"""
    with np.load(path, allow_pickle=False) as d:
        keys = set(d.files)
        if "theta" in keys:  # gpu_train.py / retrain.py 的格式：7 位元 word 單位的連續角度
            w = d["w"]
            R, B, C = w.shape
            th = torch.tensor(d["theta"] * (np.pi / 64), dtype=torch.float64)
            U = train.decode_tree(th, tree).numpy().reshape(R, B, core.N)
            return [(str(path), U, w)]
        U, w = d["U"], d["W"]
        if U.ndim == 4:
            names = [str(n) for n in d["names"]] if "names" in keys else [str(i) for i in range(len(U))]
            return [(f"{path}:{n}", U[i], w[i]) for i, n in enumerate(names)]
        return [(str(path), U, w)]


@torch.no_grad()
def free_core_floor(tg, U, w, sweeps=30):
    """逐群精確解任意對稱核心，回傳 (error_2 下限, 各群核心的特徵值)。tg 用 float64。"""
    R, B, _ = U.shape
    Ut = torch.tensor(U, device=tg.device, dtype=tg.dtype)
    P = tg.sym_outer(Ut)  # (R, B, 2926)
    Minv = []
    for r in range(R):
        M = P[r] @ P[r].T
        ev, V = torch.linalg.eigh(M)
        keep = ev > 1e-10 * ev[-1]  # 近乎重複的向量用擬反矩陣
        Minv.append((V[:, keep] / ev[keep]) @ V[:, keep].T)
    wt = torch.tensor(w, device=tg.device, dtype=tg.dtype)
    G = [wt[r] @ wt[r].T for r in range(R)]  # 從目前的核心 w w^T 出發（逐群下降，每步都不會變差）
    resid = tg.Ts.clone()
    for r in range(R):
        resid -= P[r].T @ G[r] @ P[r]
    hist = []
    for _ in range(sweeps):
        for r in range(R):
            resid += P[r].T @ G[r] @ P[r]
            G[r] = Minv[r] @ (P[r] @ resid @ P[r].T) @ Minv[r]
            G[r] = 0.5 * (G[r] + G[r].T)
            resid -= P[r].T @ G[r] @ P[r]
        hist.append(float((resid * resid).sum().sqrt()))
    # 核心若限制成 PSD、秩 <= C 的下限估計：看核心在度量 M 下的特徵值
    spectra = []
    for r in range(R):
        M = P[r] @ P[r].T
        ev, V = torch.linalg.eigh(M)
        half = (V * ev.clamp_min(0).sqrt()) @ V.T
        spectra.append(torch.linalg.eigvalsh(half @ G[r] @ half).flip(0).cpu().numpy())
    return hist, spectra


def analyse(tg, tg64, name, U, w, with_floor=True):
    R, B, C = w.shape
    out = {"name": name, "shape": [R, B, C]}
    Ut = torch.tensor(U, device="cuda", dtype=torch.float64)
    wt = torch.tensor(w, device="cuda", dtype=torch.float64)
    out["error_2"] = float(tg64.e2sq(Ut, wt).sqrt())
    out["lam_terms_h0"] = {k: float(v) for k, v in tg64.lam_terms(Ut, wt).items()}
    out["structure"] = control.structure(tg64, U, w, np.zeros((R, C)), tg.lam, tg.Q)
    # 梯度與 w >= 0 的邊界
    fit = train.Fit(tg64, U, w, rank=0)
    gv, gw = fit.grads()
    at0 = fit.pw <= 1e-12
    out["grad"] = {"gv_norm": float(gv.norm()), "gw_norm": float(gw.norm()),
                   "w_at_zero_frac": float(at0.float().mean()),
                   "w_at_zero_blocked_frac": float((at0 & (gw > 0)).float().mean()),
                   "gw_free_norm": float(gw[~(at0 & (gw > 0))].norm()),
                   "gv_per_group": [round(float(gv[0, r].norm()), 6) for r in range(R)]}
    if with_floor:
        hist, spectra = free_core_floor(tg64, U, w)
        out["free_core_floor"] = hist[-1]
        out["free_core_hist"] = [round(x, 6) for x in hist]
        neg = [float(np.sqrt(np.sum(s[s < 0] ** 2))) for s in spectra]
        tail = [float(np.sqrt(np.sum(s[C:][s[C:] > 0] ** 2))) for s in spectra]
        out["free_core_neg_norm"] = [round(x, 5) for x in neg]  # 自由核心裡負的部分（w >= 0 的欄做不出來）
        out["free_core_tail_beyond_C"] = [round(x, 5) for x in tail]  # 第 C 個之後的正特徵值（秩 C 做不出來）
        out["free_core_n_pos"] = [int(np.sum(s > 1e-6)) for s in spectra]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--public", action="store_true", help="也分析公開解（對照）")
    ap.add_argument("--no-floor", action="store_true")
    args = ap.parse_args()
    core.limit_gpu()
    tg = core.Target(need_eig=True)
    tg64 = tg.to(torch.float64)
    pub = core.load_public()
    items = []
    if args.public:
        items.append(("public(7bit)", pub["U"], np.clip(pub["w"], 0, None)))
    for f in args.files:
        items += load_any(f, pub["tree"])
    with (core.OUT / "diag.jsonl").open("a") as fh:
        for name, U, w in items:
            res = analyse(tg, tg64, name, U, w, not args.no_floor)
            fh.write(json.dumps(res) + "\n")
            s = res["structure"]
            core.log(f"{name}\n   error_2 {res['error_2']:.6f}  自由核心下限 {res.get('free_core_floor', float('nan')):.6f}"
                     f"  |gv| {res['grad']['gv_norm']:.3e} |gw| {res['grad']['gw_norm']:.3e}"
                     f"  w=0 {res['grad']['w_at_zero_frac']:.3f}（被擋 {res['grad']['w_at_zero_blocked_frac']:.3f}）\n"
                     f"   參與率 {s['participation_mean']:.2f}  群內最大重疊 {np.mean(s['mean_max_overlap']):.3f}"
                     f"  Gram 條件數中位 {np.median(s['gram_cond']):.3g}  死向量 {sum(s['dead_vectors'])}"
                     f"  E_gap(h=0) {res['lam_terms_h0']['E_gap']:.4f} pos {res['lam_terms_h0']['pos']:.3f}\n"
                     f"   各群範數 {np.round(s['group_norm'], 2).tolist()}\n"
                     f"   自由核心：負部 {res.get('free_core_neg_norm')} 秩外 {res.get('free_core_tail_beyond_C')}")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
