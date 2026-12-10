"""形狀可行性（issue #9）：從目前的分解改出新形狀，refit 權重，看三道門檻能不能滿足、lambda_eff 多少。

只做分解，不做電路：改了 B、R、brot 之後 loader 要重編（#11），這裡只回答「值不值得編」。
改 C 不動 word，原本的 loader 直接能用。

改形狀的方法（都從公開分解 (9, 127, 45, 7) 出發）：
  - C 變小：每個 r 留下最重要的 C 欄（重要度 xnorm = 該欄二體矩陣 X_rc = sum_b w_rbc u_b u_b^T
    的 ||X||_F^2，或 greedy = 單獨刪掉時 error_2^2 增加多少；C = 44 時兩者選到同樣的欄）。
  - C 變大：把最重的欄拆成兩欄（指標不變），再讓 refit 去用多出來的自由度。
  - B：每個 r 留下最重要的 B 個向量（重要度 = sum_c (w_rbc * t_rc)^2）。
  - R：刪掉最不重要的整個 r 區塊。
  - brot：把 7 位元的 word 重新量化成較少位元（四捨五入）。
之後兩步：
  1. error_2 的谷底：只對 w >= 0 最小化 error_2。谷底 > 0.020 就不可能可行（向量固定時）。
  2. 谷底夠低才做完整 refit（fit.refine + fit.land），得到 lambda_eff 與三道門檻的餘量。

用法：
    .venv/bin/python tools/dfthcsos/feasibility.py --C 44 --B 111 --R 9 --brot 7
記憶體約 1 GB（和 build.py 一樣）。
"""

import os

# 和 build.py 一樣固定單執行緒 BLAS：結果可重現，也不搶其他工作的 CPU
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import costs  # noqa: E402
import fit  # noqa: E402
import inputs  # noqa: E402
import model  # noqa: E402

PUBLIC = Path.home() / ".datasets/vqcc-public/ozertuu-quantum-sim-linalg-cache/dfthcsos/submission.npz"
BASE_COST = 244_112_066.19  # 目前最佳（#8）
N = inputs.N_ORBITALS


def log(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def load_base(path=PUBLIC):
    """公開分解：angle words（1219 x 75，7 位元）、樹、權重 (w >= 0, h >= 0)。"""
    with np.load(path, allow_pickle=False) as d:
        words = np.array(d["angle_words"], dtype=np.int64)
        tree = inputs.check_tree(d["tree_edges"])
        w, h = model.from_native(np.array(d["W"]), np.array(d["H2_I"]))
    return words, tree, w, h


def column_importance(U, w):
    """每欄 (r, c) 的 ||X_rc||_F^2，X_rc = sum_b w_rbc u_b u_b^T。U 的形狀 (R, B, N)。"""
    R, B, C = w.shape
    out = np.empty((R, C))
    for r in range(R):
        M = (U[r] @ U[r].T) ** 2  # ||X||^2 = w^T M w
        out[r] = np.einsum("bc,bd,dc->c", w[r], M, w[r])
    return out


def greedy_importance(pb, w):
    """每欄 (r, c) 單獨刪掉（其他不動）時 error_2^2 增加多少。"""
    base = model.error2(pb, w)[0]
    out = np.empty(w.shape[::2])
    for r in range(w.shape[0]):
        for c in range(w.shape[2]):
            trial = w.copy()
            trial[r, :, c] = 0
            out[r, c] = model.error2(pb, trial)[0] - base
    return out


def drop_columns(imp, w, h, C_new):
    """每個 r 留下重要度最大的 C_new 欄。"""
    keep = np.sort(np.argsort(-imp, axis=1)[:, :C_new], axis=1)
    rows = np.arange(w.shape[0])[:, None]
    return np.stack([w[r][:, keep[r]] for r in range(w.shape[0])]), h[rows, keep]


def split_columns(U, w, h, C_new, seed=0):
    """加欄：把每個 r 最重的欄拆成兩欄、各乘 1/sqrt(2)。

    X⊗X = 2 (X/sqrt2)⊗(X/sqrt2)，t 與 z 也不變，所以拆完指標完全一樣；
    再加一點擾動打破對稱，否則兩欄的梯度永遠相同。
    """
    rng = np.random.default_rng(seed)
    for _ in range(C_new - w.shape[2]):
        imp = column_importance(U, w)
        heavy = np.argmax(imp, axis=1)
        rows = np.arange(w.shape[0])
        new_w = w[rows, :, heavy] / np.sqrt(2)  # (R, B)
        new_h = h[rows, heavy] / np.sqrt(2)
        w[rows, :, heavy] = new_w
        h[rows, heavy] = new_h
        noise = 1 + 0.01 * rng.standard_normal(new_w.shape)
        w = np.concatenate([w, (new_w * noise)[:, :, None]], axis=2)
        h = np.concatenate([h, new_h[:, None]], axis=1)
    return w, h


def drop_vectors(U, words_2b, w, h, B_new):
    """每個 r 留下 B_new 個向量：重要度 = sum_c (w_rbc * t_rc)^2（向量在 h1' 與二體項裡的總權重）。"""
    t = w.sum(axis=1) + h
    imp = np.sum((w * t[:, None, :]) ** 2, axis=2)  # (R, B)
    keep = np.sort(np.argsort(-imp, axis=1)[:, :B_new], axis=1)
    R = w.shape[0]
    w_new = np.stack([w[r][keep[r]] for r in range(R)])
    # 被刪的向量原本對 t 的貢獻改放進 h，讓 h1' 與 Lambda 的起點不變太多
    h_new = h + (w.sum(axis=1) - w_new.sum(axis=1))
    words_new = np.stack([words_2b[r][keep[r]] for r in range(R)])
    U_new = np.stack([U[r][keep[r]] for r in range(R)])
    return U_new, words_new, w_new, h_new


def drop_blocks(U, words_2b, w, h, R_new):
    """留下 sum_c ||X_rc||^2 最大的 R_new 個 r 區塊。"""
    imp = column_importance(U, w).sum(axis=1)
    keep = np.sort(np.argsort(-imp)[:R_new])
    return U[keep], words_2b[keep], w[keep], h[keep]


def requantize(words, brot_old, brot_new):
    """word 換成較少位元：theta / pi = word / 2^(brot-1)，四捨五入到新的格點（mod 2^brot_new）。"""
    shift = brot_old - brot_new
    return ((words + (1 << (shift - 1))) >> shift) % (1 << brot_new) if shift > 0 else words.copy()


def error2_floor(pb, w, iters=3000):
    """向量固定時 error_2 能到多低：只對 w >= 0 最小化 error_2^2（L-BFGS-B）。"""
    shape = w.shape

    def fun(x):
        v, g = model.error2(pb, x.reshape(shape))
        return v, g.ravel()

    res = minimize(fun, w.ravel(), jac=True, method="L-BFGS-B", bounds=[(0, None)] * w.size,
                   options={"maxiter": iters, "maxcor": 30, "ftol": 0, "gtol": 1e-12})
    return float(np.sqrt(max(res.fun, 0))), res.x.reshape(shape)


def build_variant(ref, base, R, B, C, brot, drop_rule="xnorm"):
    """從公開分解改出 (R, B, C, brot)，回傳 (words, w, h)。

    drop_rule（刪欄的重要度）：xnorm = ||X_rc||^2；greedy = 單獨刪掉時 error_2^2 增加多少。
    """
    words, tree, w, h = base
    R0, B0, C0 = w.shape
    brot0 = 7
    vectors = inputs.decode_vectors(words, tree, brot0)
    U = vectors[N:].reshape(R0, B0, N)
    words_2b = words[N:].reshape(R0, B0, -1)
    if C < C0:
        if drop_rule == "greedy":
            pb = model.Problem(vectors, R0, B0, ref["oei"], ref["tei"], ref["S"], ref["beta_1"],
                               ref["electrons"], ref["ecore"])
            imp = greedy_importance(pb, w)
            del pb
        else:
            imp = column_importance(U, w)
        w, h = drop_columns(imp, w, h, C)
    elif C > C0:
        w, h = split_columns(U, w.copy(), h.copy(), C)
    if R < R0:
        U, words_2b, w, h = drop_blocks(U, words_2b, w, h, R)
    if B < B0:
        U, words_2b, w, h = drop_vectors(U, words_2b, w, h, B)
    words_new = np.concatenate([words[:N], words_2b.reshape(-1, words.shape[1])])
    if brot != brot0:
        words_new = requantize(words_new, brot0, brot)
    return words_new, w, h


def study(R, B, C, brot, J=5, margin=1e-6, rounds=8, iters=400, floor_iters=3000, loader_toffoli=None,
          drop_rule="xnorm"):
    """一個形狀的可行性：回傳 dict（可行與否、谷底、lambda_eff、餘量、T、Q、估計 cost）。"""
    import shapes

    t0 = time.time()
    ref = inputs.read_reference()
    base = load_base()
    words, w, h = build_variant(ref, base, R, B, C, brot, drop_rule)
    tree = base[1]
    vectors = inputs.decode_vectors(words, tree, brot)
    pb = model.Problem(vectors, R, B, ref["oei"], ref["tei"], ref["S"], ref["beta_1"],
                       ref["electrons"], ref["ecore"])
    start = model.evaluate(pb, w, h, with_grad=False)
    log(f"({R},{B},{C},{brot}) 起點：lambda_eff = {start['lambda_eff']:.6f}  error_1 = {start['error_1']:.6f}  "
        f"error_2 = {start['error_2']:.6f}  E_gap = {start['E_gap']:.6f}")
    floor, w_floor = error2_floor(pb, w, floor_iters)
    log(f"   error_2 谷底 = {floor:.6f}")
    if start["error_2"] > fit.ERROR_LIMIT:
        w = w_floor  # 起點 error_2 超標時，從谷底的 w 開始 refit
    if loader_toffoli is None:
        loader_toffoli = shapes.loader_estimate(R, B, brot, J)["sqrt"]
    c = costs.total_costs(R, B, C, brot, J, loader_toffoli, shapes.loader_qubits(R, B, brot, J))
    result = {"shape": [R, B, C, brot], "J": J, "drop_rule": drop_rule, "floor_iters": floor_iters,
              "e2_start": start["error_2"], "e2_floor": floor, "T": c["T"], "Q": c["Q"],
              "loader_toffoli": loader_toffoli, "feasible": False}
    if floor < fit.ERROR_LIMIT - margin:
        targets = fit.Targets(margin)
        quiet = lambda text: None  # noqa: E731
        try:
            w, h = fit.refine(pb, w, h, targets, rounds=rounds, iters=iters, log=quiet)
            w, h = fit.land(pb, w, h, targets, log=quiet)
            metrics = inputs.official_metrics(ref, words, tree, brot, w, h)
            margins = targets.margins(metrics)
            result["margins"] = {k: float(v) for k, v in margins.items()}
            result["lambda_eff"] = float(metrics["lambda_eff"])
            result["feasible"] = bool(min(margins.values()) >= margin / 2)
        except (RuntimeError, np.linalg.LinAlgError) as err:
            result["error"] = str(err)
    if result.get("lambda_eff"):
        result["cost"] = costs.cost(result["lambda_eff"], c["T"], c["Q"])
        result["delta"] = result["cost"] / BASE_COST - 1
    result["seconds"] = round(time.time() - t0, 1)
    log(f"   {json.dumps(result)}")
    return result


def main():
    parser = argparse.ArgumentParser(description="dfthcsos 形狀可行性（#9）")
    parser.add_argument("--R", type=int, default=9)
    parser.add_argument("--B", type=int, default=127)
    parser.add_argument("--C", type=int, default=45)
    parser.add_argument("--brot", type=int, default=7)
    parser.add_argument("--J", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=400)
    parser.add_argument("--drop-rule", choices=["xnorm", "greedy"], default="xnorm")
    parser.add_argument("--floor-iters", type=int, default=3000)
    parser.add_argument("--json", type=Path, help="結果附加到這個 JSON lines 檔")
    args = parser.parse_args()
    result = study(args.R, args.B, args.C, args.brot, args.J, rounds=args.rounds, iters=args.iters,
                   floor_iters=args.floor_iters, drop_rule=args.drop_rule)
    if args.json:
        with args.json.open("a") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
