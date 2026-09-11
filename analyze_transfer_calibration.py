"""Recompute paired statistics only from completed, identity-matched runs."""
import argparse
import json

import numpy as np
from scipy.stats import binomtest

from shared_eval import bootstrap_ci
from transfer_calibration import OUT, write_json


def paired(a, b):
    if a["total"] != len(a["items"]) or b["total"] != len(b["items"]):
        raise ValueError("Incomplete result")
    ids_a = [it["problem_id"] for it in a["items"]]
    ids_b = [it["problem_id"] for it in b["items"]]
    if ids_a != ids_b or len(set(ids_a)) != len(ids_a):
        raise ValueError("Paired identities differ or repeat")
    if [it["gold"] for it in a["items"]] != [it["gold"] for it in b["items"]]:
        raise ValueError("Paired references differ")
    ca, cb = ([bool(it["correct"]) for it in x["items"]] for x in (a, b))
    lost = sum(x and not y for x, y in zip(ca, cb))
    gained = sum(not x and y for x, y in zip(ca, cb))
    p = float(binomtest(gained, gained + lost).pvalue) if gained + lost else 1.
    return {"lost": lost, "gained": gained, "p_value": p,
            **bootstrap_ci(ca, cb)}


def holm(pvalues):
    ordered = sorted(pvalues, key=pvalues.get)
    adjusted, running = {}, 0.
    for i, key in enumerate(ordered):
        running = max(running, min(1., (len(ordered) - i) * pvalues[key]))
        adjusted[key] = running
    return adjusted


def summarize(split, backend="transformers"):
    suffix = "_vllm" if backend == "vllm" else ""
    results = {}
    for mode in ("baseline", "svd", "random", "fixed"):
        path = OUT / f"{split}_{mode}{suffix}" / "result.json"
        if not path.exists():
            raise FileNotFoundError(f"Run incomplete: {path}")
        results[mode] = json.loads(path.read_text())
    comparisons = {f"svd_vs_{mode}": paired(results[mode], results["svd"])
                   for mode in ("baseline", "random", "fixed")}
    primary = {k: comparisons[k]["p_value"] for k in ("svd_vs_baseline", "svd_vs_random")}
    for k, p in holm(primary).items():
        comparisons[k]["holm_p_value"] = p
    summary = {
        "split": split,
        "backend": backend,
        "status": "development_only" if split == "val" else "fixed_sample_confirmation",
        "results": {k: {x: v[x] for x in ("correct", "total", "accuracy", "wilson_ci",
                                         "boxed_rate", "token_limit_rate")}
                    for k, v in results.items()},
        "comparisons": comparisons,
        "passes_development_rule": all(results["svd"]["correct"] > results[m]["correct"]
                                       for m in ("baseline", "random")),
    }
    write_json(OUT / f"summary_{split}{suffix}.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "fresh_test"], default="val")
    parser.add_argument("--backend", choices=["transformers", "vllm"], default="transformers")
    args = parser.parse_args()
    summarize(args.split, args.backend)
