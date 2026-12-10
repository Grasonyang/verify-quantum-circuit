"""#11 第三輪的測試：對偶條件（loader_sliding）與電路拆解（loader_trace）。

執行：.venv/bin/python -m unittest tools/dfthcsos/test_loader_round3.py（約 10 秒）
"""

import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gf2  # noqa: E402
import loader_compile  # noqa: E402
import loader_sliding  # noqa: E402
import loader_table  # noqa: E402
import loader_trace  # noqa: E402


def dot(u, v):
    return bin(u & v).count("1") & 1


class TestDualCondition(unittest.TestCase):
    def test_orthogonal_complement(self):
        rng = random.Random(1)
        n = 20
        vectors = [rng.getrandbits(n) for _ in range(8)]
        vectors.append(vectors[0] ^ vectors[1])
        perp = loader_sliding.orthogonal_complement(vectors, n)
        self.assertEqual(len(perp), n - 8)
        for phi in perp:
            self.assertTrue(all(dot(phi, v) == 0 for v in vectors))

    def test_coefficients_stay_in_subspace(self):
        """W = H^T(K^⊥) 落在 E2 的 span 裡 ⇒ E1 的元素在各列的係數向量都在 K 裡。"""
        rng = random.Random(2)
        num_rows, dim = 15, 24
        rows = [rng.getrandbits(dim) for _ in range(num_rows)]
        K = [rng.getrandbits(num_rows) for _ in range(9)]
        w = loader_sliding.dual_target(rows, loader_sliding.orthogonal_complement(K, num_rows))
        # E2：W 的基底；E1：補到含住所有列
        elements = gf2.Basis()
        group = []
        for v in w + rows:
            if elements.add(v, 1 << len(group)):
                group.append(2 if v in w else 1)
        self.assertIn(1, group)
        kappa = [0] * len(group)
        for r, row in enumerate(rows):
            for e in gf2.bits_of(elements.express(row)):
                kappa[e] |= 1 << r
        k_basis = gf2.Basis()
        for v in K:
            k_basis.add(v, 0)
        for e, g in enumerate(group):
            if g == 1:
                self.assertTrue(k_basis.contains(kappa[e]))

    def test_plan_covers_all_banks(self):
        plan = loader_sliding.plan_spans(153, 8, random.Random(0))
        self.assertEqual(len(plan["V0"]), 87)
        self.assertEqual(len(plan["Vend"]), 87)
        self.assertTrue(plan["V0"].contains(1 << 152))  # 最後一個 bank 的指示函數在 P 裡
        self.assertEqual(len(plan["P"]) + len(plan["A"]) + 4, 82)  # 第一段剛好用滿 82 個 ancilla


class TestTrace(unittest.TestCase):
    def test_trace_own_loader(self):
        words = np.random.default_rng(3).integers(0, 1 << 7, (200, 75))
        tables = loader_table.loader_tables(words, 5, 7)
        with tempfile.TemporaryDirectory() as folder:
            stats = loader_compile.compile_family(words, 5, 7, folder, block_size=4, check=False)
            events, ok = loader_trace.trace(Path(folder) / "angle_k_2.kmb", tables[2], 200, 35)
        self.assertTrue(ok)
        rows, _ = loader_trace.classify(events, 200, 4, first_ancilla=8 + 35)
        self.assertEqual(len(rows), stats[2]["toffoli"])
        # 自己的編譯器：快取 AND 的因子是純 bank / low 函數，寫入的乘積秩 ≤ 2
        self.assertTrue(all(r[1] == 0 and r[2] == 0 for r in rows))
        self.assertTrue(all(r[3] <= 2 for r in rows if r[0] == "w"))


if __name__ == "__main__":
    unittest.main()
