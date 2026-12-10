"""qat.py 的測試：Givens 解碼和官方一致、梯度和有限差分一致（用小的亂數問題，不讀 FCIDUMP）。

執行：.venv/bin/python -m unittest tools/dfthcsos/test_qat.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inputs  # noqa: E402,F401  （把官方 verifiers 放進 sys.path）
import qat  # noqa: E402
from dfthcsos.scoreinfra import dfthc_math  # noqa: E402


def random_tree(n, rng):
    """隨機的 Givens 樹：每條邊的 parent 已經出現過、child 是新的。"""
    order = [0] + list(rng.permutation(np.arange(1, n)))
    return np.array([(order[rng.integers(k)], order[k]) for k in range(1, n)])


def random_target(n, rank, rng):
    """小的對稱座標 T（n(n+1)/2 維），大致是正定加一點負的。"""
    m = n * (n + 1) // 2
    F = rng.standard_normal((m, rank))
    Ts = F @ F.T / rank - 0.01 * np.eye(m)
    return qat.Target(Ts, tol=0.0)


class TestDecode(unittest.TestCase):
    def test_matches_official_and_roundtrip(self):
        rng = np.random.default_rng(1)
        tree = random_tree(9, rng)
        words = rng.integers(0, 128, size=(20, 8))
        ours = qat.decode(words.astype(float), tree, 7)
        official = dfthc_math.reconstruct_u_vectors(words / 64, tree)
        np.testing.assert_allclose(ours, official, atol=1e-14)
        back = qat.decode(qat.encode(ours, tree, 7), tree, 7)
        np.testing.assert_allclose(np.abs(back @ ours.T).diagonal(), 1.0, atol=1e-12)

    def test_decode_grad(self):
        rng = np.random.default_rng(2)
        tree = random_tree(7, rng)
        theta = rng.uniform(0, 64, size=(5, 6))
        G = rng.standard_normal((5, 7))
        v = qat.decode(theta, tree, 6)
        g = qat.decode_grad(theta, tree, 6, v, G)
        d = rng.standard_normal(theta.shape)
        eps = 1e-6
        fd = (np.sum(G * qat.decode(theta + eps * d, tree, 6)) - np.sum(G * qat.decode(theta - eps * d, tree, 6))) / (2 * eps)
        self.assertAlmostEqual(np.sum(g * d), fd, delta=1e-7 * max(1, abs(fd)))


class TestError2(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.n, self.R, self.B, self.C = 6, 2, 4, 3
        self.tg = random_target(self.n, 12, rng)
        U = rng.standard_normal((self.R * self.B, self.n))
        self.U = U / np.linalg.norm(U, axis=1, keepdims=True)
        self.w = rng.uniform(0.1, 1.0, size=(self.R, self.B, self.C))
        self.rng = rng

    def brute(self, U, w):
        """直接算 ||sum_rc x x^T - T||^2（對稱座標）。"""
        P = self.tg.sym_outer(U)
        X = np.concatenate([w[r].T @ P[r * self.B:(r + 1) * self.B] for r in range(self.R)])
        T = (self.tg.Q * self.tg.lam) @ self.tg.Q.T
        return float(np.sum((X.T @ X - T) ** 2))

    def test_value(self):
        value, _, _ = qat.error2(self.tg, self.U, self.w)
        self.assertAlmostEqual(value, self.brute(self.U, self.w), delta=1e-9)

    def test_gradients(self):
        _, gU, gw = qat.error2(self.tg, self.U, self.w)
        dU = self.rng.standard_normal(self.U.shape)
        dw = self.rng.standard_normal(self.w.shape)
        eps = 1e-6
        f = lambda s: qat.error2(self.tg, self.U + s * dU, self.w + s * dw, need_grad=False)[0]  # noqa: E731
        fd = (f(eps) - f(-eps)) / (2 * eps)
        pred = np.sum(gU * dU) + np.sum(gw * dw)
        self.assertAlmostEqual(pred, fd, delta=1e-6 * max(1, abs(fd)))


if __name__ == "__main__":
    unittest.main()
