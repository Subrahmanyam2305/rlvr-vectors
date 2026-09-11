"""Check approximate learned-basis extraction against exact small-matrix SVD."""
import unittest

import torch

from extract_learned_math_basis import leading_pair


class LeadingPairChecks(unittest.TestCase):
    def test_rectangular_and_nearly_tied_leading_components(self):
        torch.set_num_threads(1)
        generator = torch.Generator().manual_seed(53)
        for m, n in ((7, 11), (11, 7)):
            with self.subTest(shape=(m, n)):
                left, _ = torch.linalg.qr(torch.randn(m, 4, generator=generator))
                right, _ = torch.linalg.qr(torch.randn(n, 4, generator=generator))
                matrix = left @ torch.diag(torch.tensor([3., 2.9, .5, .1])) @ right.T
                u, v, audit = leading_pair(matrix)
                exact_u, exact_s, exact_vh = torch.linalg.svd(matrix, full_matrices=False)
                estimate = audit["specialization_sigma_estimate"] * torch.outer(u, v)
                exact = exact_s[0] * torch.outer(exact_u[:, 0], exact_vh[0])
                torch.testing.assert_close(estimate, exact, atol=1e-4, rtol=1e-4)
                self.assertTrue(audit["converged"])
                self.assertLess(audit["right_relative_residual"], 1e-3)
                self.assertAlmostEqual(float(u.norm()), 1., places=6)
                self.assertAlmostEqual(float(v.norm()), 1., places=6)


if __name__ == "__main__":
    unittest.main()
