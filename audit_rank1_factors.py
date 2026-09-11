"""Check cached transfer factors against the actual source checkpoint delta."""
import json
import os

import torch

from spectral_posttraining_control import tensor_index, read
from transfer_calibration import ROOT, OUT, MODELS, write_json


def main():
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Export HF_TOKEN before running scripts")
    torch.set_num_threads(1)
    base, base_revision = tensor_index(MODELS["source"])
    rlvr, rlvr_revision = tensor_index(MODELS["teacher"])
    factors = torch.load(OUT / "rank1_factors.pt", weights_only=True)
    spectral = {d["name"]: d for d in json.loads((ROOT / "outputs/spectral_data.json").read_text())}
    records = {}
    for name, f in factors.items():
        key = name + ".weight"
        delta = read(rlvr, key) - read(base, key)
        u, v, sigma = f["u"], f["v"], f["sigma"]
        records[name] = {
            "left_relative_residual": float((delta @ v - sigma*u).norm()) / sigma,
            "right_relative_residual": float((delta.T @ u - sigma*v).norm()) / sigma,
            "sigma_relative_error": abs(sigma / spectral[key]["top_singular_value"] - 1.),
            "signed_bilinear_ratio": float(u @ delta @ v) / sigma,
        }
        del delta
    summary = {k: max(r[k] for r in records.values()) for k in
               ["left_relative_residual", "right_relative_residual", "sigma_relative_error"]}
    passed = max(summary.values()) < .01
    write_json(OUT / "checkpoint_factor_audit.json", {
        "base_revision": base_revision, "rlvr_revision": rlvr_revision,
        "n": len(records), "passed": passed, "max_errors": summary, "records": records,
        "criterion": "Singular-pair residuals and leading-sigma relative errors each below 1%",
    })
    print(json.dumps({"passed": passed, **summary}, indent=2))
    if not passed:
        raise ValueError("Cached factors do not match the expected source delta")


if __name__ == "__main__":
    main()
