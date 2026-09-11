"""Real-checkpoint spectral control; CPU-only to coexist with GPU evaluation.

Compare the RLVR delta to Qwen Instruct minus its general base. The latter is an
instruction post-training checkpoint difference, not a controlled SFT-only run.
Power iteration is an approximation from below, with convergence diagnostics.
"""
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from transfer_calibration import ROOT, write_json


def tensor_index(repo):
    path = Path(snapshot_download(repo, local_files_only=True, allow_patterns=["*.safetensors"]))
    index = {}
    for f in path.glob("*.safetensors"):
        with safe_open(str(f), framework="pt", device="cpu") as sf:
            index.update({k: str(f) for k in sf.keys()})
    return index, path.name


def read(index, key):
    with safe_open(index[key], framework="pt", device="cpu") as sf:
        return sf.get_tensor(key).float()


def top_energy(matrix):
    generator = torch.Generator().manual_seed(20260910)
    # Two orthogonal starts are advanced together, then Rayleigh-Ritz gives the
    # leading singular value inside the estimated two-dimensional subspace.
    q, _ = torch.linalg.qr(torch.randn(matrix.shape[1], 2, generator=generator))
    last = None
    for iteration in range(1, 65):
        z = matrix @ q
        q, _ = torch.linalg.qr(matrix.T @ z)
        value = float(torch.linalg.svdvals(matrix @ q)[0].square())
        relative_change = abs(value - last) / max(value, 1e-30) if last is not None else None
        if iteration >= 16 and relative_change < 1e-7:
            break
        last = value
    return value, iteration, relative_change


def main():
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Export HF_TOKEN before running scripts")
    torch.set_num_threads(2)
    models = {"general": "Qwen/Qwen2.5-1.5B", "instruct": "Qwen/Qwen2.5-1.5B-Instruct",
              "math": "Qwen/Qwen2.5-Math-1.5B",
              "rlvr": "ypwang61/One-Shot-RLVR-Qwen2.5-Math-1.5B-pi1"}
    indices, revisions = {}, {}
    for role, repo in models.items():
        indices[role], revisions[role] = tensor_index(repo)
    exact = {r["name"]: r for r in json.loads((ROOT / "outputs/spectral_data.json").read_text())}
    records = []
    started = time.monotonic()
    eligible = sorted(name for name in exact if name.startswith("model.layers."))
    for name in eligible:
        row = {"name": name, "shape": exact[name]["shape"],
               "rlvr_exact_fraction": exact[name]["rank1_frac"]}
        for kind, left, right in [("instruction_posttraining", "instruct", "general"),
                                  ("rlvr", "rlvr", "math")]:
            delta = read(indices[left], name) - read(indices[right], name)
            energy = float(delta.square().sum())
            leading, iterations, change = top_energy(delta)
            row[kind] = {"rank1_fraction": leading / energy, "energy": energy,
                         "iterations": iterations, "last_relative_change": change}
            del delta
        row["rlvr_fraction_relative_error"] = abs(row["rlvr"]["rank1_fraction"] / row["rlvr_exact_fraction"] - 1.)
        records.append(row)
        if len(records) % 20 == 0:
            print(f"Spectral control [{len(records)}/{len(eligible)}] {time.monotonic()-started:.0f}s", flush=True)
    result = {"models": models, "revisions": revisions, "n_matrices": len(records),
              "method": "CPU block power iteration, block=2, max=64, min=16, tolerance=1e-7",
              "scope": "196 transformer projections. Embedding/head omitted to avoid duplicated tied-weight aliases and checkpoint serialization differences. Descriptive checkpoint comparison, not matched training runs.",
              "elapsed_seconds": time.monotonic()-started, "records": records,
              "summary": {k: {"mean": float(np.mean([r[k]["rank1_fraction"] for r in records])),
                              "median": float(np.median([r[k]["rank1_fraction"] for r in records]))}
                          for k in ("rlvr", "instruction_posttraining")},
              "max_rlvr_fraction_relative_error": max(r["rlvr_fraction_relative_error"] for r in records)}
    write_json(ROOT / "outputs/spectral_posttraining_control.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
