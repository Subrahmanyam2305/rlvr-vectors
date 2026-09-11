"""Prospectively fixed, no-refit replication of the MATH-trained coefficients."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

from analyze_transfer_calibration import paired, holm
from audit_source_training_overlap import normalize
from shared_eval import answers_match, extract_boxed, make_prompt, wilson_ci
from transfer_calibration import ROOT, OUT, DATA, SEED, digest, problem_id, write_json
from vllm_transfer_eval import checkpoint

MODES = ("baseline", "svd", "random")
REPO = "openai/gsm8k"
REVISION = "740312add88f781978c0658806c59bc2815b9866"
FILENAME = "main/test-00000-of-00001.parquet"
DATA_PATH = DATA / "gsm8k_test.json"
MANIFEST_PATH = DATA / "gsm8k_manifest.json"
LOCK_PATH = OUT / "gsm8k_replication_lock.json"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference_answer(text):
    if "####" not in text:
        raise ValueError("Missing official GSM8K answer delimiter")
    value = text.rsplit("####", 1)[1].strip()
    if not re.fullmatch(r"-?\d[\d,]*(?:\.\d+)?", value):
        raise ValueError(f"Unexpected GSM8K numerical reference: {value!r}")
    return value


def prepare_data():
    if MANIFEST_PATH.exists():
        manifest = read(MANIFEST_PATH)
        assert digest(read(DATA_PATH)) == manifest["dataset_sha256"]
        return
    import pandas as pd
    from huggingface_hub import hf_hub_download
    path = Path(hf_hub_download(REPO, FILENAME, repo_type="dataset", revision=REVISION))
    source = pd.read_parquet(path).to_dict("records")
    assert len(source) == 1319
    excluded = set()
    for split in ("train", "dev_loss", "fresh_test"):
        excluded.update(normalize(p["problem"]) for p in read(DATA / f"{split}.json"))
    excluded.update(normalize(p["problem"]) for p in read(ROOT / "data/math500.json"))
    pi1_hashes = set(read(OUT / "source_training_overlap_audit.json")["source_normalized_hashes"])
    seen, data, removed = set(), [], []
    for i, p in enumerate(source):
        text = p["question"]
        normalized = normalize(text)
        key = problem_id(text)
        reason = ("previous_selected_problem" if normalized in excluded else
                  "source_pi1" if hashlib.sha256(normalized.encode()).hexdigest() in pi1_hashes else
                  "duplicate_gsm8k" if normalized in seen else None)
        if reason:
            removed.append({"problem_id": key, "source_index": i, "reason": reason})
            continue
        seen.add(normalized)
        data.append({"problem": text, "answer": reference_answer(p["answer"]),
                     "problem_id": key, "source_index": i, "type": "GSM8K",
                     "level": "grade_school"})
    data.sort(key=lambda p: digest([SEED, p["problem_id"]]))
    write_json(DATA_PATH, data)
    write_json(MANIFEST_PATH, {
        "dataset": REPO, "revision": REVISION, "file": FILENAME,
        "source_file_sha256": sha(path), "source_n": len(source), "n": len(data),
        "seed": SEED, "dataset_sha256": digest(data),
        "problem_ids": [p["problem_id"] for p in data], "removed": removed,
        "selection": "Full test partition after prospectively specified overlap and duplicate exclusions; no outcome-based selection",
    })
    print(f"Prepared GSM8K: {len(data)} retained, {len(removed)} excluded", flush=True)


def lock():
    original = read(OUT / "confirmation_lock.json")["configuration"]
    for name, value in original["code_sha256"].items():
        assert sha(ROOT / name) == value, name
    configuration = {
        "modes": list(MODES), "n": read(MANIFEST_PATH)["n"],
        "data_sha256": sha(DATA_PATH), "manifest_sha256": sha(MANIFEST_PATH),
        "original_math_lock_sha256": sha(OUT / "confirmation_lock.json"),
        "source_overlap_audit_sha256": sha(OUT / "source_training_overlap_audit.json"),
        "protocol_sha256": sha(ROOT / "gsm8k_replication_protocol.md"),
        "code_sha256": {**original["code_sha256"],
                        **{name: sha(ROOT / name) for name in
                           ["gsm8k_replication.py", "audit_source_training_overlap.py"]}},
        "model_provenance": {m: original["validation_model_provenance"][m] for m in MODES},
        "versions": original["versions"],
        "generation": {"dtype": "float16", "temperature": 0., "repetition_penalty": 1.1,
                       "max_new_tokens": 1024, "batch_size": 1, "max_num_seqs": 1,
                       "eos_token_ids": [151645, 151643], "prompt_max_length": 2048,
                       "max_model_len": 3072, "seed": SEED},
        "primary_family": [f"{dataset}_svd_vs_{mode}" for dataset in ("math", "gsm8k")
                           for mode in ("baseline", "random")],
        "multiple_testing": "Two-sided exact McNemar with Holm over all four two-benchmark contrasts",
        "stopping": "Full retained test in all three arms regardless of MATH outcome; no interim GSM8K testing or retuning",
    }
    if LOCK_PATH.exists():
        assert read(LOCK_PATH)["configuration"] == configuration, "Replication lock changed"
    else:
        # At the prospective extension, MATH is still incomplete and uninspected.
        assert not (OUT / "summary_fresh_test_vllm.json").exists()
        write_json(LOCK_PATH, {"created_at_utc": datetime.now(timezone.utc).isoformat(),
                              "registration": "Internal prospective extension, not external preregistration",
                              "configuration": configuration})
    return configuration


def verify_lock():
    configuration = read(LOCK_PATH)["configuration"]
    assert sha(DATA_PATH) == configuration["data_sha256"]
    assert sha(MANIFEST_PATH) == configuration["manifest_sha256"]
    assert sha(OUT / "confirmation_lock.json") == configuration["original_math_lock_sha256"]
    assert sha(OUT / "source_training_overlap_audit.json") == configuration["source_overlap_audit_sha256"]
    assert sha(ROOT / "gsm8k_replication_protocol.md") == configuration["protocol_sha256"]
    for name, value in configuration["code_sha256"].items():
        assert sha(ROOT / name) == value, name
    for name, value in configuration["versions"].items():
        assert importlib.metadata.version(name) == value, name
    return configuration


def evaluate(mode):
    configuration = verify_lock()
    assert (OUT / "summary_fresh_test_vllm.json").exists(), "MATH must finish first"
    from transformers import AutoTokenizer
    import vllm
    path, intervention = checkpoint(mode)
    assert intervention == configuration["model_provenance"][mode]
    tok = AutoTokenizer.from_pretrained(path)
    problems = read(DATA_PATH)
    assert len(problems) == configuration["n"]
    directory = OUT / f"gsm8k_{mode}_vllm"
    directory.mkdir(exist_ok=True)
    manifest = {"mode": mode, "split": "gsm8k", "backend": "vllm_serial",
                "n": len(problems), "dataset_sha256": digest(problems),
                "intervention": intervention, "vllm_version": vllm.__version__,
                **configuration["generation"]}
    mp = directory / "manifest.json"
    if mp.exists():
        assert read(mp) == manifest
    write_json(mp, manifest)
    if (directory / "result.json").exists():
        return
    ip = directory / "items.jsonl"
    items = [json.loads(line) for line in ip.read_text().splitlines()] if ip.exists() else []
    assert [it["problem_id"] for it in items] == [p["problem_id"] for p in problems[:len(items)]]
    engine = vllm.LLM(model=str(path), dtype="float16", max_model_len=3072,
                      gpu_memory_utilization=.22, kv_cache_memory_bytes=256*1024**2,
                      max_num_seqs=1, max_num_batched_tokens=3072,
                      enable_prefix_caching=False, seed=SEED, generation_config="vllm")
    sampling = vllm.SamplingParams(temperature=0., max_tokens=1024,
                                   repetition_penalty=1.1, stop_token_ids=[151645, 151643])
    started = time.monotonic()
    with ip.open("a", buffering=1) as handle:
        for i in range(len(items), len(problems)):
            p = problems[i]
            prompt = tok(make_prompt(tok, p["problem"]), truncation=True,
                         max_length=2048)["input_ids"]
            generated = engine.generate([{"prompt_token_ids": prompt}], sampling,
                                         use_tqdm=False)[0].outputs[0]
            response = tok.decode(generated.token_ids, skip_special_tokens=True)
            pred = extract_boxed(response)
            item = {"idx": i, "problem_id": p["problem_id"], "gold": p["answer"],
                    "pred": pred, "correct": answers_match(pred, p["answer"]),
                    "has_boxed": bool(pred), "response": response,
                    "generated_tokens": len(generated.token_ids),
                    "hit_token_limit": generated.finish_reason == "length",
                    "type": p["type"], "level": p["level"]}
            handle.write(json.dumps(item)+"\n")
            items.append(item)
            if (i+1) % 25 == 0 or i+1 == len(problems):
                print(f"gsm8k/{mode} [{i+1}/{len(problems)}] elapsed={time.monotonic()-started:.0f}s", flush=True)
    correct = sum(it["correct"] for it in items)
    write_json(directory / "result.json", {
        "mode": mode, "split": "gsm8k", "backend": "vllm_serial", "correct": correct,
        "total": len(items), "accuracy": 100*correct/len(items),
        "wilson_ci": wilson_ci(correct, len(items)),
        "boxed_rate": sum(it["has_boxed"] for it in items)/len(items),
        "token_limit_rate": sum(it["hit_token_limit"] for it in items)/len(items),
        "elapsed_seconds_excluding_load": time.monotonic()-started, "items": items,
    })
    print(f"Completed GSM8K/{mode}", flush=True)


def analyze():
    configuration = verify_lock()
    paths = {m: OUT / f"gsm8k_{m}_vllm" for m in MODES}
    assert all((p / "result.json").exists() for p in paths.values()), "Incomplete GSM8K arm"
    data = read(DATA_PATH)
    results, hashes, diagnostics = {}, {}, {}
    for mode, path in paths.items():
        r, manifest = read(path / "result.json"), read(path / "manifest.json")
        assert r["total"] == len(r["items"]) == configuration["n"]
        assert r["mode"] == manifest["mode"] == mode
        assert r["split"] == manifest["split"] == "gsm8k"
        assert manifest["dataset_sha256"] == digest(data)
        assert manifest["intervention"] == configuration["model_provenance"][mode]
        for key, value in configuration["generation"].items():
            assert manifest[key] == value
        assert r["items"] == [json.loads(line) for line in (path / "items.jsonl").read_text().splitlines()]
        for i, (item, p) in enumerate(zip(r["items"], data)):
            assert item["idx"] == i and item["problem_id"] == p["problem_id"]
            assert item["gold"] == p["answer"]
            assert item["pred"] == extract_boxed(item["response"])
            assert item["has_boxed"] == bool(item["pred"])
            assert item["correct"] == answers_match(item["pred"], item["gold"])
            assert 1 <= item["generated_tokens"] <= 1024
            assert not item["hit_token_limit"] or item["generated_tokens"] == 1024
        assert r["correct"] == sum(it["correct"] for it in r["items"])
        assert r["accuracy"] == 100*r["correct"]/r["total"]
        assert r["wilson_ci"] == list(wilson_ci(r["correct"], r["total"]))
        assert r["boxed_rate"] == sum(it["has_boxed"] for it in r["items"])/r["total"]
        assert r["token_limit_rate"] == sum(it["hit_token_limit"] for it in r["items"])/r["total"]
        hashes[mode] = {name: sha(path / name) for name in ("manifest.json", "items.jsonl", "result.json")}
        diagnostics[mode] = {"mean_generated_tokens": statistics.mean(it["generated_tokens"] for it in r["items"]),
                             "median_generated_tokens": statistics.median(it["generated_tokens"] for it in r["items"])}
        results[mode] = r
    comparisons = {f"svd_vs_{mode}": paired(results[mode], results["svd"])
                   for mode in ("baseline", "random")}
    summary = {"status": "fixed_sample_replication", "split": "gsm8k", "backend": "vllm",
               "results": {m: {k: r[k] for k in ("correct", "total", "accuracy", "wilson_ci",
                                                 "boxed_rate", "token_limit_rate")}
                           for m, r in results.items()}, "comparisons": comparisons,
               "diagnostics": diagnostics, "audit": {"passed": True, "n_responses_regraded": 3*len(data),
                                                       "artifact_sha256": hashes}}
    write_json(OUT / "summary_gsm8k_vllm.json", summary)
    math = read(OUT / "summary_fresh_test_vllm.json")
    math_audit = read(OUT / "confirmation_audit.json")
    assert math_audit["passed"]
    assert sha(OUT / "summary_fresh_test_vllm.json") == math_audit["summary_sha256"]
    combined = {f"{benchmark}_{key}": dict(s["comparisons"][key])
                for benchmark, s in (("math", math), ("gsm8k", summary))
                for key in ("svd_vs_baseline", "svd_vs_random")}
    adjusted = holm({k: v["p_value"] for k, v in combined.items()})
    for key, p in adjusted.items():
        combined[key]["study_holm_p_value"] = p
    result = {"status": "completed_two_benchmark_study", "comparisons": combined,
              "benchmarks": {"math": math, "gsm8k": summary},
              "primary_family": configuration["primary_family"],
              "confirmed_benchmarks": [b for b in ("math", "gsm8k") if all(
                  combined[f"{b}_svd_vs_{m}"]["mean_diff_pp"] > 0 and
                  combined[f"{b}_svd_vs_{m}"]["study_holm_p_value"] < .05
                  for m in ("baseline", "random"))]}
    write_json(OUT / "summary_two_benchmark.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "benchmarks"}, indent=2))


def run_arm(mode):
    env = os.environ.copy()
    env.update({"PATH": str(ROOT / ".venv/bin")+os.pathsep+env["PATH"],
                "OMP_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false",
                "HF_HUB_DISABLE_PROGRESS_BARS": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
    with (OUT / f"gsm8k_{mode}.log").open("a", buffering=1) as handle:
        completed = subprocess.run([str(ROOT / ".venv/bin/python3"), __file__, "evaluate", "--mode", mode],
                                   cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    print(f"GSM8K {mode}: process exit {completed.returncode}", flush=True)
    return mode, completed.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "evaluate", "run", "analyze"])
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Export HF_TOKEN before running scripts")
    if args.command == "prepare":
        prepare_data()
        config = lock()
        print(f"GSM8K locked: {config['n']} examples, three methods", flush=True)
    elif args.command == "evaluate":
        if args.mode is None:
            parser.error("evaluate requires --mode")
        evaluate(args.mode)
    elif args.command == "analyze":
        analyze()
    else:
        verify_lock()
        assert read(OUT / "confirmation_audit.json")["passed"]
        assert (OUT / "calibration_numerics_audit.json").exists()
        with ThreadPoolExecutor(max_workers=3) as pool:
            statuses = dict(pool.map(run_arm, MODES))
        if any(statuses.values()):
            raise RuntimeError(f"GSM8K incomplete: {statuses}; inspect and resume unchanged")
        analyze()


if __name__ == "__main__":
    main()
