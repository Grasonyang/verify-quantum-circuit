"""收尾與複核：把存檔投影到 lambda_eff 的限制面上，再用官方 evaluate_dfthc_vectors（連續）複核，寫成一張表。

    uv run python tools/dfthcsos/fit2_landscape/finalize.py out/fit2_landscape/L2/final*.npz
步驟（全部在 CPU，一個檔約 1 分鐘）：
  1. h：向量、w 固定，解 405 個 h 讓 lambda_eff 最小（lamfit.fit_h）。只擬 error_2 的解到這裡 lambda_eff 約高 2%。
  2. 投影：(U, w, h) 一起沿 lambda_eff^2 的梯度做最小範數的牛頓投影，拉到 ref * (1 + max_pct%)。
     實測這一步幾乎不花 error_2（0.03466 → 0.03473）。
  3. 再解一次 h（U、w 不動），E_gap 精確落在下限之上。
  4. 官方函式複核，存成 <原檔名>_lam.npz（U、W、H2_I = -h）。原檔不動。
輸出附加到 out/fit2_landscape/final.jsonl。
"""

import core  # 一定要最先 import：它在 numpy 載入前把 BLAS 設成單執行緒
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import lamfit
import train


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--max-pct", type=float, default=0.2, help="lambda_eff 的目標：比目前提交高幾 %")
    ap.add_argument("--no-project", action="store_true", help="只做第 1 步（看只擬 error_2 的解 lambda_eff 多少）")
    args = ap.parse_args()
    tg = core.Target(device="cpu", dtype=torch.float64)
    for f in args.files:
        U, w, _ = core.load_ckpt(f)
        R, B, C = w.shape
        h = lamfit.fit_h(tg, U, w, rounds=3)
        m0 = lamfit.report(tg, U, w, h)
        row = {"file": str(f), "shape": [R, B, C], "error_2_before": m0["error_2"], "lambda_eff_h_only": m0["lambda_eff"],
               "E_gap_h_only": m0["E_gap"]}
        m = m0
        if not args.no_project and m0["lambda_eff_vs_ref_pct"] > args.max_pct:
            fit = train.Fit(tg, U, w, rank=8)  # rank 只影響 error_2 的梯度，這裡用不到
            fit.enable_lambda(h, max_pct=args.max_pct)
            fit.project_lambda(iters=300)
            U, w = fit.numpy(0)
            h = lamfit.fit_h(tg, U, w, rounds=3)
            m = lamfit.report(tg, U, w, h)
        row.update(m)
        out = Path(f).with_name(Path(f).stem + "_lam.npz")
        core.save_ckpt(out, U, w, h, error_2=m["error_2"], lambda_eff=m["lambda_eff"], E_gap=m["E_gap"])
        core.log(f"{f}  ({R},{B},{C})  只擬 error_2：{m0['error_2']:.6f}（h 最佳時 lambda_eff {m0['lambda_eff']:.4f}）→ "
                 f"投影後 error_2 {m['error_2']:.6f}  error_1 {m['error_1']:.1e}  E_gap {m['E_gap']:.6f}  "
                 f"Lambda {m['Lambda']:.3f}  lambda_eff {m['lambda_eff']:.4f}（{m['lambda_eff_vs_ref_pct']:+.3f}%）  "
                 f"門檻 {'OK' if m['gates_ok'] else 'FAIL'}")
        with (core.OUT / "final.jsonl").open("a") as fh:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
