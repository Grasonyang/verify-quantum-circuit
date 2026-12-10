"""quantize.py 的測試：格點座標下降的增量 error_2 和直接重算（qat.error2）一致（小的亂數問題，不讀 FCIDUMP）。

執行：.venv/bin/python -m unittest tools/dfthcsos/test_quantize.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qat  # noqa: E402
import quantize  # noqa: E402
from test_qat import random_target, random_tree  # noqa: E402


def small_problem(seed, steps=(1, 2), pairs=4):
    rng = np.random.default_rng(seed)
    n, R, B, C, brot = 8, 2, 5, 3, 7
    tree = random_tree(n, rng)
    tg = random_target(n, 12, rng)
    Ts = (tg.Q * tg.lam) @ tg.Q.T
    words = rng.integers(0, 1 << brot, size=(R * B, n - 1))
    w = rng.uniform(0.1, 1.0, size=(R, B, C))
    lat = quantize.Lattice(Ts, tg.TT, words, tree, brot, R, B, w, steps, pairs)
    return lat, tg


def direct(lat, tg):
    U = qat.decode(lat.words.astype(float), lat.tree, lat.brot)
    return qat.error2(tg, U, lat.w, need_grad=False)[0]


class TestLattice(unittest.TestCase):
    def test_start_matches_direct(self):
        lat, tg = small_problem(0)
        self.assertAlmostEqual(lat.error2sq(), direct(lat, tg), places=10)

    def test_moves_are_exact_and_downhill(self):
        lat, tg = small_problem(1)
        before = direct(lat, tg)
        moved = 0
        for a in range(lat.R * lat.B):
            accepted, total = lat.visit(a, reps=3)
            after = direct(lat, tg)
            self.assertAlmostEqual(after - before, total, places=9)
            self.assertLessEqual(total, 0.0)
            self.assertAlmostEqual(lat.error2sq(), after, places=9)
            before = after
            moved += accepted
        self.assertGreater(moved, 0)

    def test_candidates_stay_on_grid(self):
        lat, _ = small_problem(2)
        cand = lat.candidates(0)
        n = lat.words.shape[1]
        self.assertEqual(len(cand), 4 * n + 4 * 6)  # ±1、±2 各 n 個，加上 4 個角度兩兩 ±1
        self.assertTrue(np.all((cand >= 0) & (cand < 128)))
        diff = np.mod(cand - lat.words[0] + 64, 128) - 64
        self.assertTrue(np.all(np.abs(diff).sum(axis=1) >= 1))


if __name__ == "__main__":
    unittest.main()
