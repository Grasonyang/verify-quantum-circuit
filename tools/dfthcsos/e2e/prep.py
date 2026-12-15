"""第 1 步：連續擬合的 checkpoint → Givens 樹上的連續角度（7 位元 word 單位），給量化器當起點。

用法：
    .venv/bin/python tools/dfthcsos/e2e/prep.py --ckpt out/e2e/ckpt_q6.npz --out out/e2e/start_q6.npz [--tree 樹.npy]

輸出 npz：theta (R*B, 75)、w (R,B,C) >= 0、h (R,C)、tree、e2_official（官方 dfthc_math 算的連續 error_2）。
樹預設用公開的 tree_edges（樹是我們可以自己選的，這裡先沿用）。
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "4"

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import feasibility  # noqa: E402
import inputs  # noqa: E402
import model  # noqa: E402
import qat  # noqa: E402
from dfthcsos.scoreinfra import dfthc_math, reference  # noqa: E402

N = inputs.N_ORBITALS


def official_continuous(ref, U, w, H2_I):
    """官方 evaluate_dfthc_vectors（不量化，一體向量取 h1' 的特徵向量）。"""
    R, B, C = w.shape
    Wc = H2_I - w.sum(axis=1)
    z = np.einsum("rbc,rc->rb", w, -Wc)
    h1_thc = ref["oei"] - 0.5 * np.einsum("prrq->pq", ref["tei"])
    H0 = h1_thc - 0.5 * ref["electrons"] * ref["S"] + ref["beta_1"] * np.eye(N)
    h1 = H0 + np.einsum("rb,rbp,rbq->pq", z, U, U)
    V1 = np.linalg.eigh(h1)[1].T
    return dfthc_math.evaluate_dfthc_vectors(
        np.concatenate([V1, U.reshape(R * B, N)]), w, Wc, ref["S"], ref["beta_1"],
        {k: ref[k] for k in ("oei", "tei", "electrons", "ecore")}, energy_upper=reference.UPPER_ENERGY)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tree", type=Path, default=None, help="tree_edges 的 .npy；預設公開樹")
    a = ap.parse_args()
    ref = inputs.read_reference()
    with np.load(a.ckpt) as d:
        U, W, H2_I = np.array(d["U"]), np.array(d["W"]), np.array(d["H2_I"])
    R, B, C = W.shape
    U = U / np.linalg.norm(U, axis=-1, keepdims=True)
    tree = np.load(a.tree) if a.tree else feasibility.load_base()[1]
    tree = inputs.check_tree(tree)
    m = official_continuous(ref, U, W, H2_I)
    e2 = float(m["error_2"])
    # 編成角度，再解回來確認 u u^T 不變
    theta = qat.encode(U.reshape(R * B, N), tree, 7)
    U2 = qat.decode(theta, tree, 7)
    dev = float(np.max(np.abs(np.einsum("ip,iq->ipq", U2, U2) - np.einsum("ip,iq->ipq", *(2 * [U.reshape(-1, N)])))))
    w, h = model.from_native(W, H2_I)
    np.savez(a.out, theta=theta, w=w, h=h, tree=tree, e2_official=e2)
    print(json.dumps({"ckpt": str(a.ckpt), "shape": [R, B, C], "e2_official": e2,
                      "roundtrip_max_dev": dev, "official": {k: float(v) for k, v in m.items()
                                                             if np.ndim(v) == 0 and k != "brot"}}, indent=1))


if __name__ == "__main__":
    main()
