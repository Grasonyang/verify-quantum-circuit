"""二體 word 的局部搜尋（issue #9 的可行性探針）：一次改一個 word ±1，只收 error_2 變小的改動。

背景：固定向量時，C = 44 的 error_2 谷底是 0.0209，比門檻 0.020 高。
這裡讓 word 也能動，看 error_2 能不能壓回 0.020 以下。只當探針用，不是完整的重訓（那是 #10）。

一次「改動」= 二體位址 a 的 75 個 word 之一 ±1（mod 2^brot），每個位址一次評估 150 個候選。
w 固定時，error_2^2 對單一向量 u_a 的改變可以只用「和 a 有關的那一列」算出來（記號同 model.py）：
  error_2^2 = tr(M K M K) - 2 sum_r tr(K_r Phi_r) + ||T||^2
  K = blockdiag(w_r w_r^T)、M_ij = (u_i . u_j)^2、Phi_ij = <P_i, T P_j>、P_i = u_i u_i^T
  M 只有第 a 列（與行）改變 d，所以
    d(二次項) = 4 d . (KMK)_a + 2 (K d)_a^2 + 2 K_aa (d K d)
    d(一次項) = -2 [2 sum_(j in r, j != a) K_aj dPhi_aj + K_aa dPhi_aa]
  dPhi_aj = dP . (T P_j)（T P_j 先存好）；dPhi_aa 多一項 dP^T T dP，只對前幾名候選精確算。
每掃完一輪就用 L-BFGS-B 重擬 w（feasibility.error2_floor）。

用法：
    .venv/bin/python tools/dfthcsos/wordsearch.py --C 44 --sweeps 3 --out <資料夾>
記憶體約 1.5 GB（T 矩陣 267 MB、FCIDUMP、T P 53 MB）。
"""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feasibility  # noqa: E402
import fit  # noqa: E402
import inputs  # noqa: E402
import model  # noqa: E402

N = inputs.N_ORBITALS
log = feasibility.log


def target_matrix(ref):
    """T = (pq|rs) + 1/2 (S_pq d_rs + d_pq S_rs)，攤成 (N^2, N^2)（同 model.Problem）。"""
    T = ref["tei"].reshape(N * N, N * N).astype(np.float64)
    diag = np.arange(N) * (N + 1)
    T[:, diag] += 0.5 * ref["S"].reshape(-1)[:, None]
    T[diag, :] += 0.5 * ref["S"].reshape(-1)[None, :]
    return T


def outer_rows(U):
    """每列 u → vec(u u^T)。"""
    return np.einsum("ip,iq->ipq", U, U).reshape(len(U), -1)


class WordSearch:
    """二體 word 的狀態與增量評估。words 是全部位址（前 N 列是一體）。"""

    def __init__(self, ref, words, tree, brot, R, B, w):
        self.tree, self.brot, self.R, self.B = tree, brot, R, B
        self.words = words.copy()
        self.U = inputs.decode_vectors(words, tree, brot)[N:]
        self.T = target_matrix(ref)
        self.TT = float(np.sum(self.T * self.T))
        self.P = outer_rows(self.U)
        self.TP = self.T @ self.P.T  # (N^2, RB)，第 j 行是 vec(T P_j)
        self.M = (self.U @ self.U.T) ** 2
        self.set_weights(w)

    def set_weights(self, w):
        self.w = w
        R, B = self.R, self.B
        self.K = np.zeros((R * B, R * B))
        for r in range(R):
            s = slice(r * B, (r + 1) * B)
            self.K[s, s] = w[r] @ w[r].T
        self.KMK = self.K @ self.M @ self.K

    def error2sq(self):
        """完整重算一次 error_2^2（用來核對增量）。"""
        B = self.B
        linear = 0.0
        for r in range(self.R):
            s = slice(r * B, (r + 1) * B)
            linear += np.sum(self.K[s, s] * (self.P[s] @ self.TP[:, s]))
        return float(np.sum(self.M * self.KMK) - 2 * linear + self.TT)

    def candidates(self, a):
        """位址 a 的 150 個候選：75 個 word 各 ±1。"""
        base = self.words[N + a]
        cand = np.repeat(base[None, :], 2 * base.size, axis=0)
        idx = np.arange(base.size)
        cand[2 * idx, idx] += 1
        cand[2 * idx + 1, idx] -= 1
        return cand % (1 << self.brot)

    def deltas(self, a, Uc):
        """每個候選向量 Uc 讓 error_2^2 改變多少（dPhi_aa 少了 dP^T T dP，之後再補）。"""
        R, B = self.R, self.B
        r, i = divmod(a, B)
        s = slice(r * B, (r + 1) * B)
        d = (Uc @ self.U.T) ** 2 - self.M[a]
        d[:, a] = 0  # 單位向量，M_aa 永遠是 1
        X = np.stack([d[:, q * B:(q + 1) * B] @ self.w[q] for q in range(R)], axis=1)  # (n, R, C)
        dKd = np.sum(X * X, axis=(1, 2))
        Kd_a = X[:, r] @ self.w[r][i]
        K_aa = self.K[a, a]
        quad = 4 * d @ self.KMK[:, a] + 2 * Kd_a**2 + 2 * K_aa * dKd
        dP = outer_rows(Uc) - self.P[a]
        dPhi = dP @ self.TP[:, s]  # (n, B)：dP . T P_j
        K_row = self.K[a, s].copy()
        K_row[i] = 0
        linear = -2 * (2 * dPhi @ K_row + K_aa * 2 * dPhi[:, i])
        return quad + linear, dP, d, X

    def try_address(self, a, top=3, tol=1e-12):
        """在位址 a 找最好的改動；真的變小就套用，回傳 error_2^2 的改變量（沒改是 0）。"""
        cand = self.candidates(a)
        Uc = inputs.decode_vectors(cand, self.tree, self.brot)
        approx, dP, d, X = self.deltas(a, Uc)
        best = np.argsort(approx)[:top]
        TdP = self.T @ dP[best].T  # (N^2, top)
        K_aa = self.K[a, a]
        exact = approx[best] - 2 * K_aa * np.einsum("kn,nk->k", dP[best], TdP)
        k = int(np.argmin(exact))
        if exact[k] >= -tol:
            return 0.0
        c = best[k]
        self._apply(a, cand[c], Uc[c], d[c], X[c], TdP[:, k])
        return float(exact[k])

    def _apply(self, a, word_row, u, d, X, TdP):
        B = self.B
        r = a // B
        self.words[N + a] = word_row
        self.U[a] = u
        self.P[a] = np.outer(u, u).ravel()
        self.TP[:, a] += TdP
        # K D K = (K e_a)(K d)^T + (K d)(K e_a)^T，D = e_a d^T + d e_a^T
        Kd = np.concatenate([self.w[q] @ X[q] for q in range(self.R)])
        Ke = self.K[:, a]
        self.KMK += np.outer(Ke, Kd) + np.outer(Kd, Ke)
        self.M[a] += d
        self.M[:, a] += d

    def sweep(self, order, log_every=200):
        """依序試每個位址一次，回傳接受的改動數與 error_2^2 的總改變。"""
        accepted, total = 0, 0.0
        for n, a in enumerate(order):
            delta = self.try_address(int(a))
            if delta < 0:
                accepted += 1
                total += delta
            if log_every and (n + 1) % log_every == 0:
                log(f"     {n + 1}/{len(order)} 位址，接受 {accepted}，error_2^2 改變 {total:.3e}")
        return accepted, total


def run(R, B, C, brot, sweeps, floor_iters, out=None, seed=0):
    ref = inputs.read_reference()
    base = feasibility.load_base()
    words, w, h = feasibility.build_variant(ref, base, R, B, C, brot)
    tree = base[1]

    def floor_of(words, w):
        pb = model.Problem(inputs.decode_vectors(words, tree, brot), R, B, ref["oei"], ref["tei"], ref["S"],
                           ref["beta_1"], ref["electrons"], ref["ecore"])
        return feasibility.error2_floor(pb, w, floor_iters)

    e2, w = floor_of(words, w)
    log(f"({R},{B},{C},{brot}) 固定向量的 error_2 谷底 = {e2:.6f}")
    ws = WordSearch(ref, words, tree, brot, R, B, w)
    log(f"   增量模型的 error_2 = {np.sqrt(ws.error2sq()):.6f}（應和上面一樣）")
    rng = np.random.default_rng(seed)
    history = [{"sweep": 0, "e2_floor": e2, "accepted": 0}]
    for k in range(1, sweeps + 1):
        accepted, total = ws.sweep(rng.permutation(R * B))
        check = np.sqrt(ws.error2sq())
        e2, w = floor_of(ws.words, ws.w)
        ws.set_weights(w)
        changed = int(np.sum(ws.words != words))
        log(f"   第 {k} 輪：接受 {accepted} 個改動（累計改了 {changed} 個 word），"
            f"搜尋後 error_2 = {check:.6f}，重擬 w 後谷底 = {e2:.6f}")
        history.append({"sweep": k, "e2_after_search": float(check), "e2_floor": e2, "accepted": accepted,
                        "words_changed": changed})
        if out:
            out.mkdir(parents=True, exist_ok=True)
            np.savez(out / "state.npz", words=ws.words, w=w, h=h)
            (out / "history.json").write_text(json.dumps(history, indent=1))
    return ws, w, h, history


def main():
    parser = argparse.ArgumentParser(description="二體 word 的局部搜尋（#9 可行性探針）")
    parser.add_argument("--R", type=int, default=9)
    parser.add_argument("--B", type=int, default=127)
    parser.add_argument("--C", type=int, default=44)
    parser.add_argument("--brot", type=int, default=7)
    parser.add_argument("--sweeps", type=int, default=3)
    parser.add_argument("--floor-iters", type=int, default=3000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    run(args.R, args.B, args.C, args.brot, args.sweeps, args.floor_iters, args.out)


if __name__ == "__main__":
    main()
