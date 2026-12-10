"""一條指令產生完整的 dfthcsos 提交資料夾（angle_k_*.kmb + submission.npz）。

用法：
    .venv/bin/python tools/dfthcsos/build.py --loaders <loader 資料夾> --out out/dfthcsos

步驟：
  1. 模擬 loader 電路（angle_k_*.kmb），讀回每個位址的 angle word、brot、J、Toffoli 數。
  2. 讀 Givens 樹（預設 loader 資料夾裡 submission.npz 的 tree_edges 那一項），檢查格式。
     word 是在這棵樹上定義的，換樹就要換 loader，所以樹跟著 loader 走。
  3. 讀官方 FCIDUMP 與固定位移，把 word 解成向量。
  4. 擬合權重 (w, w_B)：
       --init public （預設）：從 loader 資料夾裡公開表格的 W、H2_I 出發，用我們的 refit 重新擬合。
       --init scratch：完全不用公開權重，從亂數起點先擬合 error_2，再做同樣的 refit。
  5. 用官方的 evaluate_dfthc_angle_words 再算一次指標，確認三道門檻都留了 margin。
  6. 寫出 submission.npz（U、W、H2_I、H1_I、Hsym_lower、tree_edges，外加 angle_words），
     複製 loader 電路。指標、餘量、T、Q、預估 cost 寫到資料夾旁邊的 <out>.report.json
     （不放進提交資料夾，提交裡只留官方要的檔案）。

驗證：VERIFY_OUT=<dir> scripts/verify.sh dfthcsos out/dfthcsos
記憶體：約 1.5 GB（FCIDUMP 的 76^4 張量與 (N^2, N^2) 的 T 矩陣）。
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import costs  # noqa: E402
import fit  # noqa: E402
import inputs  # noqa: E402
import model  # noqa: E402

PUBLIC_LOADERS = Path.home() / ".datasets/vqcc-public/ozertuu-quantum-sim-linalg-cache/dfthcsos"


def log(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def initial_weights(args, pb, R, B, C):
    """起點：公開表格的權重，或亂數 + error_2 擬合。"""
    if args.init == "public":
        with np.load(args.weights or (args.loaders / "submission.npz"), allow_pickle=False) as data:
            w_npz, H2_I = np.array(data["W"]), np.array(data["H2_I"])
        if w_npz.shape != (R, B, C):
            raise ValueError(f"起點權重的形狀 {w_npz.shape} 不是 {(R, B, C)}")
        return model.from_native(w_npz, H2_I)
    rng = np.random.default_rng(args.seed)
    w0 = rng.uniform(0, 0.03, (R, B, C)) * (rng.uniform(size=(R, B, C)) < 0.5)
    log(f"亂數起點（seed {args.seed}），先只擬合 error_2 {args.e2_iters} 步")
    w = fit.fit_error2(pb, w0, iters=args.e2_iters, log=log)
    # h 的起點：讓 sum t^2 約等於 E_gap 需要的量（E_gap = const + 2 neg + sum t^2 / 2）
    h = np.full((R, C), 0.5)
    return w, h


def main():
    parser = argparse.ArgumentParser(description="產生 dfthcsos 提交資料夾")
    parser.add_argument("--loaders", type=Path, default=PUBLIC_LOADERS, help="angle_k_*.kmb 所在的資料夾")
    parser.add_argument("--tree", type=Path, help="Givens 樹（.npy，或含 tree_edges 的 .npz）；預設 <loaders>/submission.npz")
    parser.add_argument("--out", type=Path, required=True, help="輸出的提交資料夾")
    parser.add_argument("--shape", type=int, nargs=3, default=[9, 127, 45], metavar=("R", "B", "C"))
    parser.add_argument("--init", choices=["public", "scratch"], default="public")
    parser.add_argument("--weights", type=Path, help="--init public 的起點 npz（預設 <loaders>/submission.npz）")
    parser.add_argument("--seed", type=int, default=0, help="--init scratch 的亂數種子")
    parser.add_argument("--e2-iters", type=int, default=40000, help="--init scratch 的 error_2 擬合步數")
    parser.add_argument("--margin", type=float, default=2e-9, help="三道門檻各留的餘量（Ha）")
    parser.add_argument("--rounds", type=int, default=8, help="augmented Lagrangian 的輪數")
    parser.add_argument("--iters", type=int, default=400, help="每輪 L-BFGS-B 的步數")
    args = parser.parse_args()
    R, B, C = args.shape
    N = inputs.N_ORBITALS
    t_start = time.time()

    log(f"1. 模擬 loader：{args.loaders}")
    loaders = inputs.read_loaders(args.loaders, num_vectors=N + R * B)
    brot, J = loaders["brot"], loaders["J"]
    log(f"   {len(loaders['files'])} 個電路，brot = {brot}，J = {J}，一趟 {loaders['loader_toffoli']:g} Toffoli，"
        f"{loaders['loader_qubits']} qubit")

    tree_file = args.tree or (args.loaders / "submission.npz")
    log(f"2. Givens 樹：{tree_file}")
    tree = inputs.read_tree(tree_file)

    log("3. 讀 FCIDUMP 與固定位移，把 word 解成向量")
    ref = inputs.read_reference()
    vectors = inputs.decode_vectors(loaders["words"], tree, brot)
    pb = model.Problem(vectors, R, B, ref["oei"], ref["tei"], ref["S"], ref["beta_1"],
                       ref["electrons"], ref["ecore"])

    log(f"4. 擬合權重（起點：{args.init}）")
    w, h = initial_weights(args, pb, R, B, C)
    start = model.evaluate(pb, w, h, with_grad=False)
    log(f"   起點：lambda_eff = {start['lambda_eff']:.9f}  error_1 = {start['error_1']:.9f}  "
        f"error_2 = {start['error_2']:.9f}  E_gap = {start['E_gap']:.9f}")
    targets = fit.Targets(args.margin)
    w, h = fit.refine(pb, w, h, targets, rounds=args.rounds, iters=args.iters, log=log)
    w, h = fit.land(pb, w, h, targets, log=log)

    log("5. 官方函式再算一次指標")
    metrics = inputs.official_metrics(ref, loaders["words"], tree, brot, w, h)
    margins = targets.margins(metrics)
    for name, value in margins.items():
        log(f"   {name:8s} 餘量 {value:.3e}")
    if min(margins.values()) < args.margin / 2:
        raise SystemExit("餘量不足，不寫出提交")

    log(f"6. 寫出 {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("angle_k_*"):
        old.unlink()
    for path in loaders["files"]:
        shutil.copyfile(path, args.out / path.name)
    w_npz, H2_I = model.to_native(w, h)
    np.savez(
        args.out / "submission.npz",
        U=vectors[N:].reshape(R, B, N),
        W=w_npz,
        H2_I=H2_I,
        H1_I=ref["H1_I"],
        Hsym_lower=ref["Hsym_lower"],
        tree_edges=tree,
        angle_words=loaders["words"],
    )
    c = costs.total_costs(R, B, C, brot, J, loaders["loader_toffoli"], loaders["loader_qubits"])
    report = {
        "init": args.init,
        "shape": [R, B, C],
        "brot": brot,
        "J": J,
        "margin_target": args.margin,
        "metrics": {k: float(v) for k, v in metrics.items()},
        "margins": {k: float(v) for k, v in margins.items()},
        "T": c["T"],
        "Q": c["Q"],
        "expected_cost": costs.cost(metrics["lambda_eff"], c["T"], c["Q"]),
        "seconds": round(time.time() - t_start, 1),
    }
    report_path = args.out.with_name(args.out.name + ".report.json")
    report_path.write_text(json.dumps(report, indent=1))
    log(f"   報告：{report_path}")
    log(f"   lambda_eff = {metrics['lambda_eff']:.10f}  T = {c['T']:g}  Q = {c['Q']}  "
        f"預估 cost = {report['expected_cost']:.8f}")


if __name__ == "__main__":
    main()
