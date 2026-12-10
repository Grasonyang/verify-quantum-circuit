"""loader 編譯器的測試：小的亂數 word 表編成電路，用官方 recover_words_from_circuits 讀回來比對。

執行：.venv/bin/python -m unittest tools/dfthcsos/test_loader.py（約 30 秒）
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
import loader_table  # noqa: E402


def random_words(num_vectors, seed, brot=7):
    return np.random.default_rng(seed).integers(0, 1 << brot, (num_vectors, 75))


class TestGF2(unittest.TestCase):
    def test_left_kernel(self):
        rng = random.Random(0)
        vectors = [rng.getrandbits(20) for _ in range(12)]
        vectors += [vectors[0] ^ vectors[3], vectors[5] ^ vectors[7] ^ vectors[1]]
        kernel = gf2.left_kernel(vectors)
        self.assertEqual(len(kernel), 2)
        for lam in kernel:
            total = 0
            for i in gf2.bits_of(lam):
                total ^= vectors[i]
            self.assertEqual(total, 0)
        pivots = [lam.bit_length() - 1 for lam in kernel]
        for lam in kernel:  # 每個 pivot 只出現在自己的 λ 裡
            self.assertEqual(sum((lam >> p) & 1 for p in pivots), 1)

    def test_canonical(self):
        basis = gf2.Basis()
        basis.add(0b1100, 1)
        basis.add(0b0110, 2)
        self.assertEqual(basis.canonical(0b1010), basis.canonical(0b1010 ^ 0b1100 ^ 0b0110))


class TestTables(unittest.TestCase):
    def test_kernel_from_shared_bits(self):
        # 每個 word 的 bit5 xor bit6 固定（和 batch 無關）時，k >= 1 的 delta 有 5 個 kernel 組合
        words = random_words(100, 1)
        pattern = np.random.default_rng(2).integers(0, 2, (100, 5))
        b65 = np.tile(pattern, 15)
        words = (words & 0b0111111) | ((((words >> 5) & 1) ^ b65) << 6)
        tables = loader_table.loader_tables(words, 5, 7)
        self.assertEqual(len(tables[0]["kernel"]), 0)
        self.assertTrue(all(len(t["kernel"]) == 5 for t in tables[1:]))

    def test_dead_words(self):
        words = np.array([[0, 5, 9]])
        tree = np.array([[0, 1], [1, 2], [0, 3]])  # word 0 是 0：orbital 1 振幅為 0，word 1 是 dead
        self.assertEqual(loader_table.dead_words(words, tree).tolist(), [[False, True, False]])


class TestCompile(unittest.TestCase):
    def compile_and_check(self, num_vectors, J, seed, **options):
        words = random_words(num_vectors, seed)
        with tempfile.TemporaryDirectory() as folder:
            # compile_family 內部用官方模擬讀回 word，不同就丟 RuntimeError
            stats = loader_compile.compile_family(words, J, 7, folder, **options)
        self.assertTrue(all(s["qubits"] <= 128 for s in stats))
        self.assertTrue(all(s["static_toffoli"] == s["toffoli"] for s in stats))
        return sum(s["toffoli"] for s in stats)

    def test_blocks(self):
        self.compile_and_check(300, 5, seed=3, block_size=4)

    def test_columns_costs_more(self):
        blocks = self.compile_and_check(200, 5, seed=4, method="blocks", block_size=4)
        columns = self.compile_and_check(200, 5, seed=4, method="columns")
        self.assertLess(blocks, columns)

    def test_other_J(self):
        self.compile_and_check(150, 3, seed=5, block_size=4)


if __name__ == "__main__":
    unittest.main()
