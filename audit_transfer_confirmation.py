"""Audit complete confirmation artifacts and summarize response diagnostics.

Refuses to inspect partial predictions. Diagnostics conditioned on generated
formatting are descriptive; they are not causal effects or subgroup tests.
"""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics

from scipy.stats import binomtest

from shared_eval import answers_match, extract_boxed, wilson_ci

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/transfer_calibration"
DATA = ROOT / "data/transfer_calibration"
MODES = ("baseline", "svd", "random", "fixed")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def main():
    paths = {mode: OUT / f"fresh_test_{mode}_vllm" for mode in MODES}
    if not all((path / "result.json").exists() for path in paths.values()):
        raise RuntimeError("All four confirmation arms must complete before audit")
    lock = read(OUT / "confirmation_lock.json")["configuration"]
    expected_hashes = {
        DATA / "fresh_test.json": lock["fresh_data_sha256"],
        DATA / "manifest.json": lock["data_manifest_sha256"],
        OUT / "rank1_factors.pt": lock["factor_sha256"],
        OUT / "checkpoint_factor_audit.json": lock["checkpoint_factor_audit_sha256"],
        ROOT / "outputs/flashinfer_python310_compat.patch": lock["environment_patch_sha256"],
        **{ROOT / name: value for name, value in lock["code_sha256"].items()},
        **{OUT / f"fit_{mode}.json": value for mode, value in lock["fit_sha256"].items()},
    }
    for path, value in expected_hashes.items():
        if sha(path) != value:
            raise ValueError(f"Locked artifact changed: {path}")
    data = read(DATA / "fresh_test.json")
    expected_ids = [p["problem_id"] for p in data]
    expected_gold = [p["answer"] for p in data]
    assert len(data) == len(set(expected_ids)) == lock["n"] == 1000
    summary = read(OUT / "summary_fresh_test_vllm.json")
    assert summary["status"] == "fixed_sample_confirmation"
    assert summary["backend"] == "vllm"
    results, diagnostics, hashes = {}, {}, {}
    common_generation = {
        "n": 1000, "max_new_tokens": 1024, "batch_size": 1,
        "max_num_seqs": 1, "temperature": 0., "repetition_penalty": 1.1,
        "eos_token_ids": [151645, 151643], "dtype": "float16",
        "prompt_max_length": 2048, "max_model_len": 3072,
        "backend": "vllm_serial", "split": "fresh_test", "seed": 20260910,
        "vllm_version": lock["versions"]["vllm"], "dataset_sha256": digest(data),
    }
    for mode, path in paths.items():
        result, manifest = read(path / "result.json"), read(path / "manifest.json")
        for key, value in common_generation.items():
            assert manifest[key] == value, (mode, key)
        assert manifest["intervention"] == lock["validation_model_provenance"][mode]
        items = result["items"]
        assert result["mode"] == manifest["mode"] == mode
        assert result["split"] == "fresh_test" and result["backend"] == "vllm_serial"
        assert result["total"] == len(items) == 1000
        assert [it["problem_id"] for it in items] == expected_ids
        assert [it["gold"] for it in items] == expected_gold
        assert [it["idx"] for it in items] == list(range(1000))
        assert items == [json.loads(line) for line in (path / "items.jsonl").read_text().splitlines()]
        for it in items:
            assert it["pred"] == extract_boxed(it["response"])
            assert it["has_boxed"] == bool(it["pred"])
            assert it["correct"] == answers_match(it["pred"], it["gold"])
            assert 1 <= it["generated_tokens"] <= 1024
            assert not it["hit_token_limit"] or it["generated_tokens"] == 1024
        correct = sum(it["correct"] for it in items)
        assert result["correct"] == correct
        assert result["accuracy"] == 100 * correct / 1000
        assert result["wilson_ci"] == list(wilson_ci(correct, 1000))
        assert result["boxed_rate"] == sum(it["has_boxed"] for it in items) / 1000
        assert result["token_limit_rate"] == sum(it["hit_token_limit"] for it in items) / 1000
        assert summary["results"][mode] == {k: result[k] for k in summary["results"][mode]}
        lengths = [it["generated_tokens"] for it in items]
        strata = {}
        for field in ("type", "level"):
            strata[field] = {}
            for value in sorted(set(it[field] for it in items)):
                subset = [it for it in items if it[field] == value]
                strata[field][value] = {"n": len(subset), "correct": sum(it["correct"] for it in subset)}
        diagnostics[mode] = {
            "mean_generated_tokens": statistics.mean(lengths),
            "median_generated_tokens": statistics.median(lengths),
            "boxed_rate": result["boxed_rate"], "token_limit_rate": result["token_limit_rate"],
            "strata_descriptive_only": strata,
        }
        results[mode] = result
        hashes[mode] = {name: sha(path / name) for name in ("manifest.json", "items.jsonl", "result.json")}
    transitions = {}
    for mode in ("baseline", "random", "fixed"):
        comparator, svd = results[mode]["items"], results["svd"]["items"]
        gains = [(a, b) for a, b in zip(comparator, svd) if not a["correct"] and b["correct"]]
        losses = [(a, b) for a, b in zip(comparator, svd) if a["correct"] and not b["correct"]]
        r = summary["comparisons"][f"svd_vs_{mode}"]
        assert (r["gained"], r["lost"]) == (len(gains), len(losses))
        p = float(binomtest(len(gains), len(gains)+len(losses)).pvalue) if gains or losses else 1.
        assert r["p_value"] == p
        assert abs(r["mean_diff_pp"] - (len(gains)-len(losses))/10) < 1e-8
        transitions[mode] = {
            "gains": len(gains), "losses": len(losses),
            "gains_from_comparator_unboxed": sum(not a["has_boxed"] for a, _ in gains),
            "gains_from_comparator_boxed_wrong": sum(a["has_boxed"] for a, _ in gains),
            "losses_to_svd_unboxed": sum(not b["has_boxed"] for _, b in losses),
            "losses_to_svd_boxed_wrong": sum(b["has_boxed"] for _, b in losses),
        }
    primary = ["svd_vs_baseline", "svd_vs_random"]
    ordered = sorted(primary, key=lambda k: summary["comparisons"][k]["p_value"])
    running = 0.
    for i, key in enumerate(ordered):
        running = max(running, min(1., (2-i)*summary["comparisons"][key]["p_value"]))
        assert summary["comparisons"][key]["holm_p_value"] == running
    audit = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(), "passed": True,
        "n_per_arm": 1000, "n_responses_regraded": 4000,
        "locked_hashes_verified": len(expected_hashes), "artifact_sha256": hashes,
        "summary_sha256": sha(OUT / "summary_fresh_test_vllm.json"),
        "diagnostics": diagnostics, "svd_transitions_vs_comparator": transitions,
        "diagnostic_scope": "Descriptive error analysis after all arms completed; no subgroup hypothesis tests or causal claims from post-treatment formatting strata.",
    }
    (OUT / "confirmation_audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    print(json.dumps({k: v for k, v in audit.items() if k not in ("artifact_sha256", "diagnostics")}, indent=2))


if __name__ == "__main__":
    main()
