"""Lock and run a fixed 1,000-problem, four-arm serial-request confirmation.

Each independent model process handles one problem at a time. Parallel processes
share the A10G; no model receives a batch of multiple problems. No interim scores
are used for stopping or selection. This entry point requires completed positive
development comparisons in both evaluation engines.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

from analyze_transfer_calibration import summarize
from transfer_calibration import ROOT, OUT, DATA, write_json


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lock():
    canonical = summarize("val", "transformers")
    accelerated = summarize("val", "vllm")
    if not canonical["passes_development_rule"] or not accelerated["passes_development_rule"]:
        raise RuntimeError("Candidate does not pass both development comparisons; preserve fresh test.")
    a = json.loads((OUT / "val_baseline/result.json").read_text())["items"]
    b = json.loads((OUT / "val_baseline_vllm/result.json").read_text())["items"]
    if [x["correct"] for x in a] != [x["correct"] for x in b]:
        raise RuntimeError("Baseline correctness differs across engines on development validation")
    factor_hash = sha(OUT / "rank1_factors.pt")
    for mode in ("svd", "random"):
        fit = json.loads((OUT / f"fit_{mode}.json").read_text())
        if fit["factor_sha256"] != factor_hash:
            raise ValueError("Current factors differ from those used during fitting")
    audit = json.loads((OUT / "checkpoint_factor_audit.json").read_text())
    if not audit["passed"] or audit["n"] != 196:
        raise ValueError("Source checkpoint factor audit failed")
    configuration = {
        "n": 1000, "backend": "vllm_serial", "modes": ["baseline", "svd", "random", "fixed"],
        "max_new_tokens": 1024, "batch_size_per_model": 1, "max_num_seqs_per_model": 1,
        "temperature": 0., "repetition_penalty": 1.1,
        "primary_contrasts": ["svd_vs_baseline", "svd_vs_random"],
        "multiple_testing": "Holm over the two primary two-sided exact McNemar tests",
        "stopping": "Fixed 1000 problems in every arm; no interim testing or sample-size changes",
        "fresh_data_sha256": sha(DATA / "fresh_test.json"),
        "data_manifest_sha256": sha(DATA / "manifest.json"),
        "factor_sha256": sha(OUT / "rank1_factors.pt"),
        "checkpoint_factor_audit_sha256": sha(OUT / "checkpoint_factor_audit.json"),
        "fit_sha256": {m: sha(OUT / f"fit_{m}.json") for m in ("svd", "random")},
        "code_sha256": {name: sha(ROOT / name) for name in [
            "transfer_calibration.py", "vllm_transfer_eval.py", "shared_eval.py",
            "analyze_transfer_calibration.py", "run_transfer_confirmation.py"]},
        "versions": {name: importlib.metadata.version(name) for name in
                     ["torch", "transformers", "vllm", "math-verify", "numpy", "scipy"]},
        "environment_patch_sha256": sha(ROOT / "outputs/flashinfer_python310_compat.patch"),
        "validation_model_provenance": {m: json.loads((OUT / f"val_{m}_vllm/manifest.json").read_text())["intervention"]
                                        for m in ("baseline", "svd", "random", "fixed")},
        "development": {"transformers": canonical["results"], "vllm": accelerated["results"]},
    }
    path = OUT / "confirmation_lock.json"
    if path.exists():
        if json.loads(path.read_text())["configuration"] != configuration:
            raise ValueError("Frozen confirmation configuration changed")
    else:
        write_json(path, {"created_at_utc": datetime.now(timezone.utc).isoformat(),
                          "registration": "Internal prospective lock, not external preregistration",
                          "configuration": configuration})
    return path


def run_arm(mode):
    env = os.environ.copy()
    env.update({"PATH": str(ROOT / ".venv/bin") + os.pathsep + env["PATH"],
                "OMP_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false",
                "HF_HUB_DISABLE_PROGRESS_BARS": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
    log = OUT / f"confirmation_{mode}.log"
    with log.open("a", buffering=1) as handle:
        result = subprocess.run([str(ROOT / ".venv/bin/python3"), "vllm_transfer_eval.py",
                                 "--mode", mode, "--split", "fresh_test"],
                                cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    print(f"{mode}: process exit {result.returncode}", flush=True)
    return mode, result.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--workers", type=int, choices=[1, 2, 3, 4], default=4)
    args = parser.parse_args()
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Export HF_TOKEN before running scripts")
    path = lock()
    print(f"Confirmation locked: {path}", flush=True)
    if args.prepare_only:
        return
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        statuses = dict(pool.map(run_arm, ["baseline", "svd", "random", "fixed"]))
    if any(statuses.values()):
        raise RuntimeError(f"One or more arms incomplete: {statuses}; inspect logs and resume unchanged")
    summarize("fresh_test", "vllm")


if __name__ == "__main__":
    main()
