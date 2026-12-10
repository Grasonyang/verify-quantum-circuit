"""化學題新形狀的長時間連續訓練（GPU，不量化）。

問題：更便宜的形狀 (R, B, C) 在「不量化」時，error_2 最低能到多少？
#44 在 CPU 上只跑了約 6,000 步就停（每步 0.16 秒），新形狀都比對照差 1.3～2.4 倍，但還在降。
研究報告（results/research-2026-12-11/chem-generators.md）估計：連續 error_2 要 ≤ 約 0.0165，
量化後才有機會過 0.020 的門檻。這支程式在 GPU 上跑幾十萬步，回答「能不能到 0.0165」。

做法（和 dfinit.optimize_cartesian 相同的參數化，只是搬到 GPU）：
  向量 u = v / |v|（直角座標，沒有 Givens 角度的條件數問題），權重 w = p^2（自動保持 >= 0），
  loss = error_2^2（gpu.Problem.error2sq，fp32 直接算殘差）。
  最佳化器：torch 的 L-BFGS（strong Wolfe 線搜尋），每一段 N 步後存檔、記錄。

用法：
    .venv/bin/python tools/dfthcsos/gpu_train.py --R 18 --B 63 --C 23 --steps 200000 --out c18.npz
    .venv/bin/python tools/dfthcsos/gpu_train.py --R 18 --B 63 --C 23 --start c18.npz --steps 100000 --out c18b.npz
輸出 npz 的格式和 retrain.py 一樣（theta：7 位元 word 單位的連續角度、w、h），可直接接 dfinit.py refit、quantize.py。
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feasibility  # noqa: E402
import gpu  # noqa: E402
import inputs  # noqa: E402
import qat  # noqa: E402

log = feasibility.log


def load_start(args, ref, tree):
    """起點：--start 的 npz，或 #44 的 DF 起點（FCIDUMP 兩體張量的特徵分解）。回傳 (U, w)。"""
    if args.start is not None:
        with np.load(args.start) as d:
            theta, w = d["theta"], d["w"]
        return qat.decode(theta, tree, 7), w
    import dfinit
    import retrain
    tr = dfinit.start_point(retrain.Trainer, args.R, args.B, args.C, seed=args.seed, log=log)
    return qat.decode(tr.theta, tree, 7), tr.w


def run_scipy(args, pb, tree, U0, w0, ref):
    """scipy L-BFGS-B，函數與梯度在 GPU 上算（同 dfinit.optimize_cartesian，只是快約 8 倍）。

    實測 torch 的 L-BFGS 在這個問題上明顯比 scipy 的 L-BFGS-B 慢（同樣 1,000 步 error_2 約 0.12），
    fp64 也一樣，所以差別在最佳化器本身；預設改用 scipy。
    """
    from scipy.optimize import minimize

    R, B, C = w0.shape
    dt = pb.dtype
    shape, nu = w0.shape, U0.size

    def evaluate(x, scale):
        V = torch.tensor(x[:nu].reshape(U0.shape) * scale, device="cuda", dtype=dt, requires_grad=True)
        w = torch.tensor(x[nu:].reshape(shape), device="cuda", dtype=dt, requires_grad=True)
        U = V / V.norm(dim=1, keepdim=True)
        loss = pb.error2sq(U, w)
        loss.backward()
        return float(loss), V.grad.cpu().double().numpy().ravel() * scale, w.grad.cpu().double().numpy().ravel()

    # 前置調整（同 CPU 版）：用起點的梯度決定 scale
    _, gV, gw = evaluate(np.concatenate([U0.ravel(), w0.ravel()]), 1.0)
    scale = 1.0 if args.no_scale else float(np.sqrt(np.mean(gw**2)) / max(np.sqrt(np.mean(gV**2)), 1e-30))
    log(f"   前置調整 scale = {scale:.3g}")

    def fun(x):
        value, gV, gw = evaluate(x, scale)
        return value, np.concatenate([gV, gw])

    x = np.concatenate([(U0 / scale).ravel(), w0.ravel()])
    bounds = [(None, None)] * nu + [(0, None)] * w0.size
    t0, done, best = time.time(), 0, None
    while done < args.steps:
        res = minimize(fun, x, jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": args.chunk, "maxcor": args.history, "ftol": 0, "gtol": 1e-14})
        x = res.x
        done += args.chunk
        V = x[:nu].reshape(U0.shape)
        U, w = V / np.linalg.norm(V, axis=1, keepdims=True), x[nu:].reshape(shape)
        e2 = float(np.sqrt(max(res.fun, 0)))
        if best is None or e2 <= best:
            best = e2
            np.savez(args.out, theta=qat.encode(U, tree, 7), w=w, h=np.zeros((R, C)))
        elapsed = time.time() - t0
        log(f"   {done} 步：error_2 = {e2:.6f}（最佳 {best:.6f}，{elapsed:.0f} 秒，{res.nit} 次迭代）")
        if args.json:
            with args.json.open("a") as f:
                f.write(json.dumps({"shape": [R, B, C], "steps": done, "e2": e2, "seconds": round(elapsed)}) + "\n")
        if res.nit < args.chunk // 10:
            log(f"   L-BFGS-B 提早停（{res.message}），結束")
            break
    finish(args, ref, tree)


def finish(args, ref, tree):
    """用 fp64 的 CPU 版複核存下來的檔。"""
    with np.load(args.out) as d:
        U, w = qat.decode(d["theta"], tree, 7), d["w"]
    tg = qat.Target.from_reference(ref, tol=0.0)
    check = float(np.sqrt(max(qat.error2(tg, U, w, need_grad=False)[0], 0)))
    log(f"完成：存檔 {args.out}，fp64 複核 error_2 = {check:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--R", type=int, required=True)
    parser.add_argument("--B", type=int, required=True)
    parser.add_argument("--C", type=int, required=True)
    parser.add_argument("--start", type=Path)
    parser.add_argument("--steps", type=int, default=200000, help="L-BFGS 總步數")
    parser.add_argument("--chunk", type=int, default=2000, help="每段步數（每段存檔、記錄一次）")
    parser.add_argument("--history", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--wparam", choices=["square", "abs"], default="square",
                        help="權重的參數化：w = p^2 或 w = |p|（都保證 w >= 0）")
    parser.add_argument("--opt", choices=["scipy", "torch"], default="scipy",
                        help="scipy：和 CPU 版相同的 L-BFGS-B（w >= 0 用邊界），只把函數與梯度放到 GPU；torch：torch 的 L-BFGS")
    parser.add_argument("--no-scale", action="store_true", help="關掉向量座標的前置調整")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--json", type=Path, help="每段的結果附加到這個 JSON lines 檔")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False  # TF32 只有 10 位元尾數，會把 4e-4 的殘差吃掉
    ref = inputs.read_reference()
    tree = feasibility.load_base()[1]
    dt = getattr(torch, args.dtype)
    pb = gpu.Problem(ref, tree, dtype=dt)
    U0, w0 = load_start(args, ref, tree)
    R, B, C = w0.shape
    assert (R, B, C) == (args.R, args.B, args.C), f"起點形狀 {w0.shape} 和參數不符"

    if args.opt == "scipy":
        return run_scipy(args, pb, tree, U0, w0, ref)

    # 前置調整：向量座標乘上 scale，讓向量與權重的梯度同量級（同 dfinit.optimize_cartesian）。
    # 沒有這一步時 L-BFGS 的初始曲率估計被權重主導，向量幾乎不動，收斂慢一倍以上。
    wfun = (lambda p: p * p) if args.wparam == "square" else torch.abs
    p0 = np.sqrt(np.maximum(w0, 0)) if args.wparam == "square" else np.maximum(w0, 0)
    P = torch.tensor(p0, device="cuda", dtype=dt, requires_grad=True)
    U0t = torch.tensor(U0, device="cuda", dtype=dt, requires_grad=True)
    pb.error2sq(U0t, wfun(P)).backward()
    gU = U0t.grad - (U0t.grad * U0t).sum(dim=1, keepdim=True) * U0t  # 投影掉長度方向
    scale = 1.0 if args.no_scale else float(P.grad.pow(2).mean().sqrt() / gU.pow(2).mean().sqrt().clamp_min(1e-30))
    P.grad = None
    log(f"   前置調整 scale = {scale:.3g}")
    V = torch.tensor(U0 / scale, device="cuda", dtype=dt, requires_grad=True)

    def loss_fn():
        Vs = V * scale
        U = Vs / Vs.norm(dim=1, keepdim=True)
        return pb.error2sq(U, wfun(P))

    opt = torch.optim.LBFGS([V, P], lr=1, max_iter=args.chunk, history_size=args.history,
                            tolerance_grad=0, tolerance_change=0, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = loss_fn()
        loss.backward()
        return loss

    t0 = time.time()
    with torch.no_grad():
        e0 = float(loss_fn()) ** 0.5
    log(f"({R},{B},{C}) 起點 error_2 = {e0:.6f}")
    done, best = 0, e0
    while done < args.steps:
        opt.step(closure)
        done += args.chunk
        with torch.no_grad():
            e2 = max(float(loss_fn()), 0.0) ** 0.5
        U = (V / V.norm(dim=1, keepdim=True)).detach().cpu().double().numpy()  # scale 不影響方向
        w = wfun(P).detach().cpu().double().numpy()
        if e2 <= best:
            best = e2
            np.savez(args.out, theta=qat.encode(U, tree, 7), w=w, h=np.zeros((R, C)))
        elapsed = time.time() - t0
        log(f"   {done} 步：error_2 = {e2:.6f}（最佳 {best:.6f}，{elapsed:.0f} 秒）")
        if args.json:
            with args.json.open("a") as f:
                f.write(json.dumps({"shape": [R, B, C], "steps": done, "e2": e2, "seconds": round(elapsed)}) + "\n")
        state = opt.state[opt._params[0]]
        if state.get("n_iter", 0) == 0 or not np.isfinite(e2):
            log("   L-BFGS 停了（沒有可走的方向），結束")
            break
    finish(args, ref, tree)


if __name__ == "__main__":
    main()
