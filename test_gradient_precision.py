from types import SimpleNamespace
import unittest

import torch

from audit_gradient_precision import measure
from transfer_calibration import CalibratedLinear


class GradientPrecisionTest(unittest.TestCase):
    def test_scaling_recovers_small_half_precision_gradient(self):
        base = torch.nn.Linear(1, 1, bias=False).half().requires_grad_(False)
        base.weight.zero_()
        adapter = CalibratedLinear(base, {'u': torch.ones(1), 'v': torch.ones(1), 'sigma': 1.})

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = adapter

            def forward(self, input_ids, labels, use_cache=False):
                return SimpleNamespace(loss=(self.proj(input_ids).float()-labels).square().mean())

        x = torch.tensor([[1e-4]], dtype=torch.float16)
        target = torch.tensor([[1e-4]], dtype=torch.float32)
        data = [{'input_ids': x, 'labels': target}]
        model = Model()
        small = measure(model, {'proj': adapter}, data, 1)['scalar_gradient']['proj']
        scaled = measure(model, {'proj': adapter}, data, 4096)['scalar_gradient']['proj']
        expected = -2*float(x[0, 0])*float(target[0, 0])
        self.assertEqual(small, 0.)
        self.assertLess(abs(scaled/expected-1), .002)
        self.assertEqual(float(adapter.coefficient.detach()), 0.)
        self.assertIsNone(base.weight.grad)


if __name__ == '__main__':
    unittest.main()
