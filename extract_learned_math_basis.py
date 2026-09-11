"""Frozen mathematical-specialization directions for the learned-basis control."""
import hashlib
import json
import os
import time
from pathlib import Path

import torch

from spectral_posttraining_control import tensor_index, read
from transfer_calibration import ROOT, OUT, SEED, write_json


def leading_pair(matrix):
    generator = torch.Generator().manual_seed(SEED)
    q, _ = torch.linalg.qr(torch.randn(matrix.shape[1], 2, generator=generator))
    last = None
    converged = False
    for iteration in range(1, 257):
        q, _ = torch.linalg.qr(matrix.T @ (matrix @ q))
        left, values, right_t = torch.linalg.svd(matrix @ q, full_matrices=False)
        u, sigma, v = left[:, 0], float(values[0]), q @ right_t[0]
        energy = sigma**2
        change = abs(energy-last)/max(energy, 1e-30) if last is not None else None
        left_residual = float((matrix @ v-sigma*u).norm())/sigma
        right_residual = float((matrix.T @ u-sigma*v).norm())/sigma
        residual = max(left_residual, right_residual)
        if iteration >= 16 and change < 1e-7 and residual < 1e-3:
            converged = True
            break
        last = energy
    u, v = u/u.norm(), v/v.norm()
    if u[u.abs().argmax()] < 0:
        u, v = -u, -v
    assert torch.isfinite(u).all() and torch.isfinite(v).all() and sigma > 0
    return u.contiguous(), v.contiguous(), {
        "specialization_sigma_estimate": sigma, "iterations": iteration,
        "last_relative_energy_change": change, "left_relative_residual": left_residual,
        "right_relative_residual": right_residual, "converged": converged,
        "rank1_fraction_estimate": energy/float(matrix.square().sum()),
    }


def main():
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Export HF_TOKEN before running scripts")
    torch.set_num_threads(1)
    decision = json.loads((OUT / "learned_control_decision_lock.json").read_text())
    for name, value in decision["sha256"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == value, name
    path = OUT / "math_basis_factors.pt"
    if path.exists():
        audit = json.loads((OUT / "math_basis_extraction_audit.json").read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == audit["factor_sha256"]
        print("Existing learned basis verified", flush=True)
        return
    configs = json.loads((OUT / "model_configuration_audit.json").read_text())
    indices, revisions = {}, {}
    for role, repo in (("math", "Qwen/Qwen2.5-Math-1.5B"), ("general", "Qwen/Qwen2.5-1.5B")):
        indices[role], revisions[role] = tensor_index(repo)
        assert revisions[role] == configs[repo.replace("/", "--")]["revision"]
    source = torch.load(OUT / "rank1_factors.pt", weights_only=True)
    assert len(source) == 196
    factors, records = {}, []
    started = time.monotonic()
    for name in sorted(source):
        key = name + ".weight"
        delta = read(indices["math"], key)-read(indices["general"], key)
        u, v, diagnostic = leading_pair(delta)
        factors[name] = {"u": u, "v": v, "sigma": source[name]["sigma"]}
        assert u.shape == source[name]["u"].shape and v.shape == source[name]["v"].shape
        records.append({"name": name, "shape": list(delta.shape),
                        "transferred_rlvr_sigma": source[name]["sigma"], **diagnostic})
        del delta
        if len(records) % 20 == 0 or len(records) == 196:
            print(f"Learned basis [{len(records)}/196] elapsed={time.monotonic()-started:.0f}s", flush=True)
    torch.save(factors, path)
    audit = {"basis": "Qwen Math base minus Qwen general base, with RLVR singular values",
             "revisions": revisions, "n_projections": len(records),
             "method": "CPU FP32 block power iteration, block=2, min=16, max=256, energy-change tolerance=1e-7, pair-residual tolerance=1e-3",
             "records": records, "n_converged": sum(r["converged"] for r in records),
             "max_relative_pair_residual": max(max(r["left_relative_residual"], r["right_relative_residual"]) for r in records),
             "factor_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
             "source_sigma_factor_sha256": hashlib.sha256((OUT/"rank1_factors.pt").read_bytes()).hexdigest(),
             "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "elapsed_seconds": time.monotonic()-started,
             "scope": "Approximate leading directions from non-RLVR mathematical specialization; no fitting labels or test outcomes used for extraction."}
    write_json(OUT / "math_basis_extraction_audit.json", audit)
    print(json.dumps({k: v for k, v in audit.items() if k != "records"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
