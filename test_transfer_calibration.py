"""Scientific integrity checks for the new scalar-transfer experiment."""
import copy
import json
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from transfer_calibration import (CalibratedLinear, DATA, digest, problem_id,
                                  reference_answer, merge_adapters)
from shared_eval import load_math500_split
from analyze_transfer_calibration import holm, paired
from audit_calibration_numerics import initial_gradient


class TransferChecks(unittest.TestCase):
    def test_gradient_diagnostic_matches_dense_weight_projection(self):
        torch.manual_seed(18)
        base = nn.Linear(7, 5, bias=True).double().requires_grad_(False)
        factors = {"u": torch.randn(5), "v": torch.randn(7), "sigma": 1.7}
        adapter = CalibratedLinear(base, factors)

        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = adapter

            def forward(self, input_ids, labels, use_cache=False):
                return SimpleNamespace(loss=(self.proj(input_ids)-labels).square().mean())

        encoded = [{"input_ids": torch.randn(2, 7, dtype=torch.float64),
                    "labels": torch.randn(2, 5, dtype=torch.float64)} for _ in range(2)]
        diagnostic = initial_gradient(TinyModel(), {"proj": adapter}, encoded, {"proj": .7})
        weight = base.weight.detach().clone().requires_grad_()
        loss = sum((nn.functional.linear(x["input_ids"], weight, base.bias)-x["labels"])
                   .square().mean() for x in encoded)/len(encoded)
        dense_gradient, = torch.autograd.grad(loss, weight)
        direction = torch.outer(adapter.u, adapter.v)
        expected = float((dense_gradient*direction).sum()/direction.norm())
        self.assertAlmostEqual(diagnostic["unit_frobenius_per_projection_gradient"]["proj"],
                               expected, places=5)
        self.assertAlmostEqual(diagnostic["unit_frobenius_projected_gradient_norm"],
                               abs(expected), places=5)

    def test_adapter_matches_dense_update_and_has_scalar_gradient(self):
        torch.manual_seed(42)
        base = nn.Linear(7, 5, bias=True).double().requires_grad_(False)
        u, v = torch.randn(5), torch.randn(7)
        factors = {"u": u / u.norm(), "v": v / v.norm(), "sigma": 1.3}
        adapter = CalibratedLinear(base, factors)
        x = torch.randn(2, 3, 7, dtype=torch.float64)
        self.assertTrue(torch.equal(adapter(x), base(x)))
        adapter.coefficient.data.fill_(0.7)
        dense = nn.functional.linear(
            x, base.weight + adapter.coefficient * 1.3 * torch.outer(adapter.u, adapter.v),
            base.bias)
        torch.testing.assert_close(adapter(x), dense)
        adapter(x).square().sum().backward()
        self.assertGreater(abs(float(adapter.coefficient.grad)), 0)
        self.assertTrue(all(p.grad is None for p in base.parameters()))
        self.assertIsNone(adapter.u.grad)
        self.assertIsNone(adapter.v.grad)

    def test_merge_keeps_intervention(self):
        torch.manual_seed(12)
        base = nn.Linear(7, 5, bias=True).requires_grad_(False)
        factors = {"u": torch.randn(5), "v": torch.randn(7), "sigma": 0.2}
        adapter = CalibratedLinear(base, factors)
        adapter.coefficient.data.fill_(-0.6)
        model = nn.Module()
        model.block = nn.Module()
        model.block.proj = adapter
        x = torch.randn(4, 7)
        expected = adapter(x).detach()
        merge_adapters(model, {"block.proj": adapter})
        self.assertIsInstance(model.block.proj, nn.Linear)
        torch.testing.assert_close(model.block.proj(x), expected)

    def test_reference_formats(self):
        self.assertEqual(reference_answer(r"Answer $\boxed{\frac{1}{2}}$"), r"\frac{1}{2}")
        self.assertEqual(reference_answer(r"Answer $\boxed 2$"), "2")
        self.assertEqual(reference_answer(r"Answer $\fbox{9}$"), "9")
        self.assertEqual(reference_answer("No explicit reference answer"), "")

    def test_frozen_partitions_are_disjoint_and_hash_verified(self):
        manifest = json.loads((DATA / "manifest.json").read_text())
        seen = {problem_id(p["problem"]) for p in load_math500_split("all")}
        for name, meta in manifest["splits"].items():
            records = json.loads((DATA / f"{name}.json").read_text())
            self.assertEqual(digest(records), meta["sha256"])
            ids = [problem_id(p["problem"]) for p in records]
            self.assertEqual(ids, meta["problem_ids"])
            self.assertEqual(len(ids), len(set(ids)))
            self.assertFalse(seen.intersection(ids))
            seen.update(ids)

    def test_pairing_rejects_reordered_problems(self):
        a = {"total": 2, "items": [
            {"problem_id": "a", "correct": True, "gold": "1"},
            {"problem_id": "b", "correct": False, "gold": "2"}]}
        b = copy.deepcopy(a)
        b["items"].reverse()
        with self.assertRaises(ValueError):
            paired(a, b)
        self.assertEqual(paired(a, a)["p_value"], 1.)

    def test_holm_accounts_for_two_primary_contrasts(self):
        self.assertEqual(holm({"baseline": 0.02, "random": 0.03}),
                         {"baseline": 0.04, "random": 0.04})


if __name__ == "__main__":
    unittest.main()
