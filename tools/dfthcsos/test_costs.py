"""costs.py 的測試：和官方 SpinFreeData_V1 逐一比對，並重現公開最佳的 Q=405、T=12862。

執行：.venv/bin/python -m unittest tools/dfthcsos/test_costs.py
"""

import itertools
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import costs  # noqa: E402

VERIFIERS = Path.home() / ".datasets/google-vqcc/data/verifiers"
sys.path.insert(0, str(VERIFIERS))
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1  # noqa: E402
from dfthcsos.verify import heuristic_costs as official_heuristic  # noqa: E402


class TestCosts(unittest.TestCase):
    def test_public_best_shape(self):
        # 公開最佳：(R, B, C, brot) = (9, 127, 45, 7)，J = 5，loader 一趟 3220 Toffoli、128 qubit
        c = costs.total_costs(9, 127, 45, 7, J=5, loader_toffoli=3220, loader_qubits=128)
        self.assertEqual(c["T"], 12862)
        self.assertEqual(c["Q"], 405)
        self.assertEqual((c["outer_toffoli"], c["inner_toffoli"], c["givens_toffoli"]), (335, 4137, 1950))
        self.assertAlmostEqual(costs.cost(46.86302189339243, c["T"], c["Q"]), 244114635.97508943, places=3)

    def test_official_baseline(self):
        # 官方範例：(65, 60, 60)，brot 12 → 846 + 9461 + 3450 = 13,757 Toffoli
        h = costs.heuristic_costs(65, 60, 60, 12)
        self.assertEqual(h["toffoli"], 13757)

    def test_matches_official_on_grid(self):
        shapes = itertools.product([1, 4, 9, 16, 65], [8, 16, 33, 64, 127, 128], [10, 45, 60], [6, 7, 8, 12, 16])
        checked = 0
        for R, B, C, brot in shapes:
            model = SpinFreeData_V1(R=R, B=B, C=C, N=76, chi=10, beta=brot)
            try:
                want = official_heuristic(76, R, B, C, brot)
                model.inner_state_prep()
            except ValueError:
                with self.assertRaises(ValueError):
                    costs.heuristic_costs(R, B, C, brot)
                continue
            got = costs.heuristic_costs(R, B, C, brot)
            with self.subTest(R=R, B=B, C=C, brot=brot):
                self.assertEqual(got["outer_toffoli"], want["outer_state_prep_toffoli"])
                self.assertEqual(got["inner_toffoli"], want["inner_state_prep_toffoli"])
                self.assertEqual(got["givens_toffoli"], want["givens_rotations_toffoli"])
                self.assertEqual(got["persistent_qubits"], want["persistent_qubits"])
                self.assertEqual(got["temporary_qubits"], want["temporary_qubits"])
                self.assertEqual(got["toffoli"], want["toffoli"])
            checked += 1
        self.assertGreater(checked, 400)


if __name__ == "__main__":
    unittest.main()
