"""讀 dfthcsos 的輸入：官方資料（FCIDUMP、固定位移）與 loader 電路（angle_k_*.kmb）。

讀檔、模擬、解碼都用官方驗證程式自己的函式（verifiers/dfthcsos/scoreinfra），
這樣算出來的數字和官方驗證一模一樣。
"""

import sys
from pathlib import Path

import numpy as np

VERIFIERS = Path.home() / ".datasets/google-vqcc/data/verifiers"
if str(VERIFIERS) not in sys.path:
    sys.path.insert(0, str(VERIFIERS))

from dfthcsos.scoreinfra import circuits as official_circuits  # noqa: E402
from dfthcsos.scoreinfra import dfthc_math, reference  # noqa: E402

N_ORBITALS = reference.ORBITALS  # 76


def read_loaders(folder, num_vectors, seed=0, shots=4):
    """模擬 loader 電路，讀回每個位址的 angle word。

    回傳 dict：words (num_vectors, N-1)、brot、J、loader_toffoli（一趟）、loader_qubits、files。
    shots 只用來讀 word（官方驗證用 64），每個位址的 word 本來就不該隨量測結果改變。
    """
    family = official_circuits.load_circuits(Path(folder))
    words, layout, toffoli = official_circuits.recover_words_from_circuits(
        family, num_vectors=num_vectors, num_angles=N_ORBITALS - 1,
        shots_per_address=shots, seed=seed,
    )
    files = sorted(Path(folder).glob("angle_k_*.km[bx]"), key=lambda p: int(p.stem.split("_")[-1]))
    return {
        "words": words,
        "brot": layout.brot,
        "J": layout.batch_size,
        "loader_toffoli": toffoli / 2,  # 官方回傳正反兩趟合計
        "loader_qubits": max(int(c.num_qubits) for c in family),
        "files": files,
    }


def check_tree(edges):
    """官方對 tree_edges 的要求：(N-1, 2) 的整數、根是 0、每條邊的 parent 已經出現過、child 是新的。"""
    edges = np.asarray(edges, dtype=np.int64)
    if edges.shape != (N_ORBITALS - 1, 2):
        raise ValueError(f"tree_edges 的形狀要是 {(N_ORBITALS - 1, 2)}，拿到 {edges.shape}")
    seen = {0}
    for parent, child in edges:
        if parent not in seen or child in seen:
            raise ValueError(f"邊 ({parent}, {child}) 不符合「parent 先出現、child 是新的」")
        seen.add(int(child))
    return edges


def read_tree(path):
    """從 .npy 或 .npz（取 tree_edges 這一項）讀 Givens 樹，不讀其他東西。"""
    path = Path(path)
    if path.suffix == ".npy":
        edges = np.load(path, allow_pickle=False)
    else:
        with np.load(path, allow_pickle=False) as data:
            edges = np.array(data["tree_edges"])
    return check_tree(edges)


def decode_vectors(words, tree, brot):
    """angle word 在樹上解成單位向量（官方的解碼函式）。"""
    vectors = dfthc_math.reconstruct_u_vectors(words / (1 << (brot - 1)), tree)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def read_reference():
    """FCIDUMP（官方會先核對 SHA-256）與固定的對稱位移 S、beta_1。"""
    ref = reference.load_reference(reference.check_fcidump())
    shifts = reference.load_fixed_shifts()
    S = np.asarray(dfthc_math.symmetric_from_lower(shifts["Hsym_lower"], N_ORBITALS), dtype=np.float64)
    beta_1 = float(shifts["H1_I"]) - 0.5 * float(np.trace(S))
    return {
        "oei": ref["oei"],
        "tei": ref["tei"],
        "electrons": int(ref["electrons"]),
        "ecore": float(ref["ecore"]),
        "S": S,
        "beta_1": beta_1,
        "H1_I": np.asarray(shifts["H1_I"]),
        "Hsym_lower": np.asarray(shifts["Hsym_lower"]),
    }


def official_metrics(ref, words, tree, brot, w, h):
    """用官方的 evaluate_dfthc_angle_words 算指標（最後的把關）。"""
    W = -(w.sum(axis=1) + h)  # 官方的 W = w_B - sum_b w，這裡 w_B = -h
    return dfthc_math.evaluate_dfthc_angle_words(
        words, w, W, ref["S"], ref["beta_1"],
        {"oei": ref["oei"], "tei": ref["tei"], "electrons": ref["electrons"], "ecore": ref["ecore"]},
        brot=brot, tree_edges=tree, energy_upper=reference.UPPER_ENERGY,
    )
