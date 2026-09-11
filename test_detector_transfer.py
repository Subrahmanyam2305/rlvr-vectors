import unittest

import torch
from torch import nn

from detector_transfer import DetectorLinear, factors


class DetectorTransferTest(unittest.TestCase):
    def test_dense_forward_gradient_and_fixed_loss_scaling(self):
        torch.manual_seed(17)
        base = nn.Linear(7, 5, bias=True).double()
        factor = {'v': torch.randn(7, dtype=torch.float64), 'sigma': .8}
        adapter = DetectorLinear(base, factor, 1.7).double()
        x = torch.randn(2, 3, 7, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.equal(adapter(x), base(x)))
        with torch.no_grad():
            adapter.output.normal_(std=.2)
        dense = base.weight + torch.outer(adapter.output*adapter.sigma, adapter.v)
        expected = torch.nn.functional.linear(x, dense, base.bias)
        torch.testing.assert_close(adapter(x), expected)
        ordinary = torch.autograd.grad(adapter(x).square().mean(), (adapter.output, x))
        reference = torch.autograd.grad(expected.square().mean(), (adapter.output, x))
        for a, b in zip(ordinary, reference):
            torch.testing.assert_close(a, b)
        scaled = torch.autograd.grad(adapter(x).square().mean()*4096, adapter.output)[0]/4096
        torch.testing.assert_close(scaled, ordinary[0])
        self.assertFalse(base.weight.requires_grad)
        self.assertFalse(adapter.v.requires_grad)

    def test_matched_factor_dimensions_and_scales(self):
        fs = factors()
        self.assertEqual(len(fs['svd']), 196)
        self.assertEqual(sum(f['output_dim'] for f in fs['svd'].values()), 645120)
        self.assertEqual(sum(f['v'].numel() for f in fs['svd'].values()), 508928)
        for name, f in fs['svd'].items():
            for mode in ('random', 'math_basis'):
                self.assertEqual(fs[mode][name]['sigma'], f['sigma'])
                self.assertEqual(fs[mode][name]['v'].shape, f['v'].shape)
                self.assertAlmostEqual(float(fs[mode][name]['v'].norm()), 1., places=5)


if __name__ == '__main__':
    unittest.main()
