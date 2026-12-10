"""一條指令產生完整的 dfthcsos 提交資料夾（angle_k_*.kmb + submission.npz）。

用法：
    .venv/bin/python tools/dfthcsos/build.py --loaders <loader 資料夾> --out out/dfthcsos

步驟：
  1. 模擬 loader 電路（angle_k_*.kmb），讀回每個位址的 angle word、brot、J、Toffoli 數。
  2. 讀 Givens 樹（預設 loader 資料夾裡 submission.npz 的 tree_edges 那一項），檢查格式。
     word 是在這棵樹上定義的，換樹就要換 loader，所以樹跟著 loader 走。
  3. 讀官方 FCIDUMP 與固定位移，把 word 解成向量。
  4. 擬合權重 (w, w_B)：從公開表格的 W、H2_I 出發（預設 <loaders>/submission.npz，
     可用 --weights 換），用我們自己的 refit（fit.py）重新擬合。
     完全不用公開權重、從亂數開始的試驗到不了公開水準，見 README。
  5. 用官方的 evaluate_dfthc_angle_words 再算一次指標，確認三道門檻都留了 margin。
  6. 寫出 submission.npz（U、W、H2_I、H1_I、Hsym_lower、tree_edges，外加 angle_words），
     複製 loader 電路。指標、餘量、T、Q、預估 cost 寫到資料夾旁邊的 <out>.report.json
     （不放進提交資料夾，提交裡只留官方要的檔案）。

驗證：VERIFY_OUT=<dir> scripts/verify.sh dfthcsos out/dfthcsos
記憶體：約 1 GB（FCIDUMP 的 76^4 張量與 (N^2, N^2) 的 T 矩陣）。

數值決定性：BLAS 的執行緒數會改變浮點加總順序，讓結果在 1e-7 量級上不同，
所以在 import numpy 之前把 OpenBLAS 等固定成單執行緒。
"""

import os

# 一定要在 import numpy 之前設定，才會生效（見上方「數值決定性」）
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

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


def initial_weights(path, R, B, C):
    """refit 的起點：npz 裡的 W、H2_I，換成 (w >= 0, h >= 0)。"""
    with np.load(path, allow_pickle=False) as data:
        w_npz, H2_I = np.array(data["W"]), np.array(data["H2_I"])
    if w_npz.shape != (R, B, C):
        raise ValueError(f"起點權重的形狀 {w_npz.shape} 不是 {(R, B, C)}")
    return model.from_native(w_npz, H2_I)


def main():
    parser = argparse.ArgumentParser(description="產生 dfthcsos 提交資料夾")
    parser.add_argument("--loaders", type=Path, default=PUBLIC_LOADERS, help="angle_k_*.kmb 所在的資料夾")
    parser.add_argument("--tree", type=Path, help="Givens 樹（.npy，或含 tree_edges 的 .npz）；預設 <loaders>/submission.npz")
    parser.add_argument("--out", type=Path, required=True, help="輸出的提交資料夾")
    parser.add_argument("--shape", type=int, nargs=3, default=[9, 127, 45], metavar=("R", "B", "C"))
    parser.add_argument("--weights", type=Path, help="refit 起點的 npz（W、H2_I）；預設 <loaders>/submission.npz")
    parser.add_argument(
        "--margin", type=float, default=1e-6,
        help="三道門檻各留的餘量（Ha）。預設 1e-6 和公開解相同：Kaggle 是 x86，BLAS 與本機不同，"
        "餘量太小可能在 Kaggle 上 FAIL（化學 FAIL 整份就是 0 分）",
    )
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

    weights_file = args.weights or (args.loaders / "submission.npz")
    log(f"4. 擬合權重，起點：{weights_file}")
    targets = fit.Targets(args.margin)
    w, h = initial_weights(weights_file, R, B, C)
    start = model.evaluate(pb, w, h, with_grad=False)
    log(f"   起點：lambda_eff = {start['lambda_eff']:.9f}  error_1 = {start['error_1']:.9f}  "
        f"error_2 = {start['error_2']:.9f}  E_gap = {start['E_gap']:.9f}")
    w, h = fit.refine(pb, w, h, targets, rounds=args.rounds, iters=args.iters, log=log)
    try:
        w, h = fit.land(pb, w, h, targets, log=log)
    except RuntimeError as err:
        raise SystemExit(f"找不到同時滿足三道門檻的權重（{err}），不寫出提交")

    log("5. 官方函式再算一次指標")
    metrics = inputs.official_metrics(ref, loaders["words"], tree, brot, w, h)
    margins = targets.margins(metrics)
    for name, value in margins.items():
        log(f"   {name:8s} 餘量 {value:.3e}")
    if min(margins.values()) < max(1e-9, args.margin / 2):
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
        "start_weights": str(weights_file),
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
