"""gpu.py 的測試：GPU 的 error_2 和梯度要和 CPU 版 qat.py 一致。沒有 GPU 時跳過。"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feasibility  # noqa: E402
import inputs  # noqa: E402
import qat  # noqa: E402

try:
    import torch
    HAVE_CUDA = torch.cuda.is_available()
except ImportError:
    HAVE_CUDA = False


@unittest.skipUnless(HAVE_CUDA, "需要 torch 與 CUDA（uv sync --group gpu）")
class TestGpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import gpu
        cls.ref = inputs.read_reference()
        words, cls.tree, w, _ = feasibility.load_base()
        rng = np.random.default_rng(0)
        # 公開分解的前 2 個 r 區塊、加一點雜訊（不在格點上，梯度才不特殊）
        cls.theta = words[76:76 + 2 * 127].astype(float) + rng.normal(0, 0.3, (254, 75))
        cls.w = w[:2] * (1 + 0.1 * rng.normal(size=w[:2].shape))
        cls.pb = gpu.Problem(cls.ref, cls.tree, dtype=torch.float64)

    def test_value_and_grad_match_qat(self):
        U = qat.decode(self.theta, self.tree, 7)
        tg = qat.Target.from_reference(self.ref, tol=0.0)
        v, gU, gw = qat.error2(tg, U, self.w)
        gtheta = qat.decode_grad(self.theta, self.tree, 7, U, gU)
        th = torch.tensor(self.theta, device="cuda", dtype=torch.float64, requires_grad=True)
        wt = torch.tensor(self.w, device="cuda", dtype=torch.float64, requires_grad=True)
        e = self.pb.error2sq(self.pb.decode(th, 7), wt)
        e.backward()
        self.assertAlmostEqual(float(e), v, delta=1e-9 * v)
        np.testing.assert_allclose(wt.grad.cpu().numpy(), gw, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(th.grad.cpu().numpy(), gtheta, rtol=1e-6, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
