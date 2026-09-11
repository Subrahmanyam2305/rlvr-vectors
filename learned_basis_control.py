"""A predeclared learned mathematical-basis control; original artifacts stay intact."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import os
import random
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from transfer_calibration import (ROOT, OUT, DATA, SEED, CalibratedLinear, load_model,
    encode_training, completion_loss, coefficients, set_coefficients, merge_adapters,
    seed_all, digest, write_json)
from shared_eval import make_prompt, extract_boxed, answers_match, wilson_ci
from analyze_transfer_calibration import paired, holm
from audit_calibration_numerics import initial_gradient

FACTORS = OUT / "math_basis_factors.pt"
FIT = OUT / "fit_math_basis.json"
FIT_LOCK = OUT / "math_basis_fit_lock.json"
LOCK = OUT / "learned_control_execution_lock.json"
MERGED = OUT / "merged_math_basis"
SPLITS = {"fresh_test": (DATA / "fresh_test.json", 1000, "math"),
          "gsm8k": (DATA / "gsm8k_test.json", 1319, "gsm8k")}
GENERATION = {"backend": "vllm_serial", "dtype": "float16", "temperature": 0.,
    "max_new_tokens": 1024, "batch_size": 1, "max_num_seqs": 1,
    "repetition_penalty": 1.1, "eos_token_ids": [151645, 151643],
    "prompt_max_length": 2048, "max_model_len": 3072, "seed": SEED}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8*1024**2), b""):
            value.update(block)
    return value.hexdigest()


def fit_configuration():
    decision = read(OUT / "learned_control_decision_lock.json")
    for name, value in decision["sha256"].items():
        assert sha(ROOT / name) == value, name
    extraction = read(OUT / "math_basis_extraction_audit.json")
    assert sha(FACTORS) == extraction["factor_sha256"]
    original_lock = read(OUT / "confirmation_lock.json")["configuration"]
    assert sha(OUT/"rank1_factors.pt") == original_lock["factor_sha256"]
    names = ["learned_basis_control.py", "extract_learned_math_basis.py",
             "spectral_posttraining_control.py", "transfer_calibration.py",
             "shared_eval.py", "analyze_transfer_calibration.py", "audit_calibration_numerics.py"]
    files = [DATA / "train.json", DATA / "dev_loss.json", FACTORS,
             OUT / "rank1_factors.pt", OUT / "math_basis_extraction_audit.json",
             OUT / "fit_svd.json", OUT / "fit_random.json",
             OUT / "learned_control_decision_lock.json"]
    return {"code_sha256": {name: sha(ROOT/name) for name in names},
            "artifact_sha256": {str(p.relative_to(ROOT)): sha(p) for p in files},
            "models": read(OUT / "model_configuration_audit.json"),
            "versions": {p: importlib.metadata.version(p) for p in
                         ("torch", "transformers", "vllm", "numpy", "scipy", "math-verify")},
            "fit": {"n_train": 256, "n_dev": 64, "trainable_scalars": 196,
                    "epochs": 2, "lr": .05, "batch_size": 1, "accumulation": 4,
                    "gradient_norm_clip": 1., "coefficient_bounds": [-4., 4.], "seed": SEED}}


def verify_fit_lock(create=False):
    configuration = fit_configuration()
    if create and not FIT_LOCK.exists():
        write_json(FIT_LOCK, {"created_at": datetime.now(timezone.utc).isoformat(),
                             "configuration": configuration})
    assert read(FIT_LOCK)["configuration"] == configuration
    return configuration


def attach_control(model):
    factors = torch.load(FACTORS, weights_only=True)
    assert len(factors) == 196
    model.requires_grad_(False)
    adapters = {}
    for name in sorted(factors):
        base = model.get_submodule(name)
        adapter = CalibratedLinear(base, factors[name])
        parent, child = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), child, adapter)
        adapters[name] = adapter
    return adapters


def train():
    verify_fit_lock(create=True)
    if FIT.exists():
        assert read(FIT)["fit_lock_sha256"] == sha(FIT_LOCK)
        print("Existing control fit verified", flush=True)
        return
    seed_all()
    started = time.monotonic()
    model, tok, revision = load_model()
    assert revision == read(OUT/"model_configuration_audit.json")["Qwen--Qwen2.5-1.5B-Instruct"]["revision"]
    adapters = attach_control(model)
    params = [a.coefficient for a in adapters.values()]
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 196
    train_records, dev_records = read(DATA / "train.json"), read(DATA / "dev_loss.json")
    encoded, dev = encode_training(tok, train_records), encode_training(tok, dev_records)
    assert len(encoded) == 256 and len(dev) == 64
    optimizer = torch.optim.Adam(params, lr=.05)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    history = [{"epoch": 0, "dev_loss": completion_loss(model, dev), "coefficients": coefficients(adapters)}]
    initial_difference = history[0]["dev_loss"]-read(OUT/"fit_svd.json")["history"][0]["dev_loss"]
    assert abs(initial_difference) < 1e-5, "Zero-update target development loss changed"
    print(f"math_basis: initial dev loss {history[-1]['dev_loss']:.9f}", flush=True)
    order, order_hashes = list(range(len(encoded))), []
    for epoch in (1, 2):
        random.Random(SEED+epoch).shuffle(order)
        order_hashes.append(digest(order))
        model.train()
        losses = []
        optimizer.zero_grad()
        for position, i in enumerate(order):
            loss = model(**encoded[i], use_cache=False).loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite control loss")
            (loss/4).backward()
            losses.append(float(loss.detach()))
            if (position+1) % 4 == 0:
                norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                optimizer.step()
                with torch.no_grad():
                    for p in params:
                        p.clamp_(-4, 4)
                optimizer.zero_grad()
            if (position+1) % 32 == 0:
                print(f"math_basis epoch {epoch} [{position+1}/256] loss={np.mean(losses[-32:]):.4f} grad={float(norm):.4f}", flush=True)
        dev_loss = completion_loss(model, dev)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "dev_loss": dev_loss, "coefficients": coefficients(adapters)})
        write_json(OUT / "fit_math_basis_progress.json", history)
        print(f"math_basis epoch {epoch}: dev loss={dev_loss:.9f}", flush=True)
    selected = min(history, key=lambda h: (h["dev_loss"], h["epoch"]))
    write_json(FIT, {"mode": "math_basis", "basis": "Math base minus general base; RLVR singular values",
        "model_revision": revision, "train_sha256": digest(train_records),
        "dev_sha256": digest(dev_records), "n_train": 256, "n_dev": 64,
        "seed": SEED, "lr": .05, "epochs": 2, "trainable_scalars": 196,
        "factor_sha256": sha(FACTORS), "fit_lock_sha256": sha(FIT_LOCK),
        "zero_update_dev_loss_difference_from_original": initial_difference,
        "epoch_order_sha256": order_hashes, "elapsed_seconds": time.monotonic()-started,
        "selection": "minimum dev completion NLL, tie to earliest epoch",
        "selected": selected, "history": history})


def provenance():
    return {"mode": "math_basis", "target_revision": read(FIT)["model_revision"],
            "factor_sha256": sha(FACTORS), "fit_sha256": sha(FIT), "fit_lock_sha256": sha(FIT_LOCK)}


def execution_configuration():
    verify_fit_lock()
    assert read(FIT)["fit_lock_sha256"] == sha(FIT_LOCK)
    return {"fit_configuration_sha256": sha(FIT_LOCK), "model_provenance": provenance(),
            "decision_lock_sha256": sha(OUT / "learned_control_decision_lock.json"),
            "data_sha256": {split: sha(path) for split, (path, _, _) in SPLITS.items()},
            "generation": GENERATION, "primary_family": read(OUT / "learned_control_decision_lock.json")["primary_family"]}


def lock():
    configuration = execution_configuration()
    if not LOCK.exists():
        write_json(LOCK, {"created_at": datetime.now(timezone.utc).isoformat(), "configuration": configuration,
                         "note": "Selected control weights are defined by the locked target revision, factors and coefficients; exact merged serialization is verified before inference."})
    assert read(LOCK)["configuration"] == configuration
    print(f"Control execution locked at {read(LOCK)['created_at']}", flush=True)


def verify_lock():
    assert read(LOCK)["configuration"] == execution_configuration()


def verify_checkpoint():
    assert read(MERGED / "intervention.json") == provenance()
    audit = read(OUT / "math_basis_numerics_audit.json")
    assert audit["all_saved_tensors_exactly_match_reconstructed_intervention"]
    for name, value in audit["saved_tensor_sha256"].items():
        assert sha(MERGED/name) == value, name


def merge():
    verify_lock()
    # Keep all GPU memory available for the backward numerical diagnostic.
    assert (OUT / "summary_two_benchmark.json").exists(), "Original study must finish before merge audit"
    if (MERGED / "intervention.json").exists():
        verify_checkpoint()
        return
    torch.set_num_threads(2)
    model, tok, revision = load_model()
    assert revision == provenance()["target_revision"]
    encoded = encode_training(tok, read(DATA / "dev_loss.json"))
    adapters = attach_control(model)
    selected = read(FIT)["selected"]["coefficients"]
    gradient = initial_gradient(model, adapters, encoded, selected)
    set_coefficients(adapters, selected)
    assert coefficients(adapters) == selected
    adapter_nll = completion_loss(model, encoded)
    merge_adapters(model, adapters)
    merged_nll = completion_loss(model, encoded)
    assert model.config.tie_word_embeddings
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    model.save_pretrained(MERGED, safe_serialization=True)
    tok.save_pretrained(MERGED)
    state, checked = model.state_dict(), []
    for path in sorted(MERGED.glob("*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as sf:
            for key in sf.keys():
                assert torch.equal(sf.get_tensor(key), state[key].detach().cpu()), key
                checked.append(key)
    assert set(checked) == set(dict(model.named_parameters()))
    audit = {"target_revision": revision, "n_dev": len(encoded),
             "adapter_dev_nll": adapter_nll, "merged_dev_nll": merged_nll,
             "merge_nll_change": merged_nll-adapter_nll, "fit_record_dev_nll": read(FIT)["selected"]["dev_loss"],
             "all_saved_tensors_exactly_match_reconstructed_intervention": True,
             "n_saved_tensors_verified": len(checked), "tied_head_preserved": True,
             "initial_gradient": gradient, "saved_tensor_sha256": {p.name: sha(p) for p in MERGED.glob("*.safetensors")}}
    write_json(OUT / "math_basis_numerics_audit.json", audit)
    write_json(MERGED / "intervention.json", provenance())
    print(json.dumps({k: v for k, v in audit.items() if k != "initial_gradient"}, indent=2), flush=True)


def evaluate(split):
    verify_lock()
    verify_checkpoint()
    from transformers import AutoTokenizer
    import vllm
    torch.set_num_threads(4 if split == "fresh_test" else 2)
    path, n, _ = SPLITS[split]
    problems = read(path)
    assert len(problems) == n
    directory = OUT / f"{split}_math_basis_vllm"
    directory.mkdir(exist_ok=True)
    manifest = {"mode": "math_basis", "split": split, "n": n, **GENERATION,
                "vllm_version": vllm.__version__, "dataset_sha256": digest(problems),
                "intervention": provenance(), "execution_lock_sha256": sha(LOCK)}
    mp = directory / "manifest.json"
    if mp.exists():
        assert read(mp) == manifest
    write_json(mp, manifest)
    if (directory / "result.json").exists():
        return
    ip = directory / "items.jsonl"
    items = [json.loads(line) for line in ip.read_text().splitlines()] if ip.exists() else []
    assert [it["problem_id"] for it in items] == [p["problem_id"] for p in problems[:len(items)]]
    tok = AutoTokenizer.from_pretrained(MERGED)
    engine = vllm.LLM(model=str(MERGED), dtype="float16", max_model_len=3072,
        gpu_memory_utilization=.22, kv_cache_memory_bytes=256*1024**2,
        max_num_seqs=1, max_num_batched_tokens=3072, enable_prefix_caching=False,
        seed=SEED, generation_config="vllm")
    sampling = vllm.SamplingParams(temperature=0., max_tokens=1024, repetition_penalty=1.1,
                                   stop_token_ids=[151645, 151643])
    started = time.monotonic()
    with ip.open("a", buffering=1) as handle:
        for i in range(len(items), n):
            p = problems[i]
            prompt = tok(make_prompt(tok, p["problem"]), truncation=True, max_length=2048)["input_ids"]
            generated = engine.generate([{"prompt_token_ids": prompt}], sampling, use_tqdm=False)[0].outputs[0]
            response = tok.decode(generated.token_ids, skip_special_tokens=True)
            pred = extract_boxed(response)
            item = {"idx": i, "problem_id": p["problem_id"], "gold": p["answer"],
                "pred": pred, "correct": answers_match(pred, p["answer"]), "has_boxed": bool(pred),
                "response": response, "generated_tokens": len(generated.token_ids),
                "hit_token_limit": generated.finish_reason == "length", "type": p["type"], "level": p["level"]}
            handle.write(json.dumps(item)+"\n")
            items.append(item)
            if (i+1) % 25 == 0 or i+1 == n:
                print(f"{split}/math_basis [{i+1}/{n}] elapsed={time.monotonic()-started:.0f}s", flush=True)
    correct = sum(it["correct"] for it in items)
    write_json(directory / "result.json", {"mode": "math_basis", "split": split, "backend": "vllm_serial",
        "correct": correct, "total": n, "accuracy": 100*correct/n, "wilson_ci": wilson_ci(correct, n),
        "boxed_rate": sum(it["has_boxed"] for it in items)/n,
        "token_limit_rate": sum(it["hit_token_limit"] for it in items)/n, "items": items})
    print(f"Completed learned control on {split}", flush=True)


def analyze():
    verify_lock()
    verify_checkpoint()
    assert all((OUT/f"{s}_math_basis_vllm/result.json").exists() for s in SPLITS), "Incomplete control"
    original = read(OUT / "summary_two_benchmark.json")
    assert original["status"] == "completed_two_benchmark_study"
    assert original["benchmarks"]["math"] == read(OUT / "summary_fresh_test_vllm.json")
    assert original["benchmarks"]["gsm8k"] == read(OUT / "summary_gsm8k_vllm.json")
    result = copy.deepcopy(original)
    hashes, diagnostics = {}, {}
    for split, (data_path, n, benchmark) in SPLITS.items():
        directory = OUT / f"{split}_math_basis_vllm"
        r, manifest, data = read(directory / "result.json"), read(directory / "manifest.json"), read(data_path)
        assert r["mode"] == manifest["mode"] == "math_basis" and r["split"] == manifest["split"] == split
        assert r["total"] == len(r["items"]) == len(data) == n
        assert manifest["intervention"] == provenance() and manifest["dataset_sha256"] == digest(data)
        assert manifest["execution_lock_sha256"] == sha(LOCK)
        for key, value in GENERATION.items():
            assert manifest[key] == value, key
        assert r["items"] == [json.loads(line) for line in (directory/"items.jsonl").read_text().splitlines()]
        for i, (it, p) in enumerate(zip(r["items"], data)):
            assert it["idx"] == i and it["problem_id"] == p["problem_id"] and it["gold"] == p["answer"]
            assert it["pred"] == extract_boxed(it["response"]) and it["has_boxed"] == bool(it["pred"])
            assert it["correct"] == answers_match(it["pred"], it["gold"])
            assert 1 <= it["generated_tokens"] <= 1024
            assert not it["hit_token_limit"] or it["generated_tokens"] == 1024
        assert r["correct"] == sum(it["correct"] for it in r["items"])
        assert r["accuracy"] == 100*r["correct"]/n and r["wilson_ci"] == list(wilson_ci(r["correct"], n))
        assert r["boxed_rate"] == sum(it["has_boxed"] for it in r["items"])/n
        assert r["token_limit_rate"] == sum(it["hit_token_limit"] for it in r["items"])/n
        svd_path = OUT / f"{split}_svd_vllm/result.json"
        if benchmark == "math":
            old_audit = read(OUT/"confirmation_audit.json")
            assert old_audit["passed"] and sha(OUT/"summary_fresh_test_vllm.json") == old_audit["summary_sha256"]
            expected = old_audit["artifact_sha256"]["svd"]["result.json"]
        else:
            old_audit = original["benchmarks"]["gsm8k"]["audit"]
            assert old_audit["passed"]
            expected = old_audit["artifact_sha256"]["svd"]["result.json"]
        assert sha(svd_path) == expected
        svd_result = read(svd_path)
        for mode in ("baseline", "random"):
            comparator_path = OUT / f"{split}_{mode}_vllm/result.json"
            assert sha(comparator_path) == old_audit["artifact_sha256"][mode]["result.json"]
            recomputed = paired(read(comparator_path), svd_result)
            previous = original["comparisons"][f"{benchmark}_svd_vs_{mode}"]
            assert all(previous[k] == v for k, v in recomputed.items())
        comparison = paired(r, svd_result)
        result["comparisons"][f"{benchmark}_svd_vs_math_basis"] = comparison
        result["benchmarks"][benchmark]["comparisons"]["svd_vs_math_basis"] = comparison
        result["benchmarks"][benchmark]["results"]["math_basis"] = {
            k: r[k] for k in ("correct", "total", "accuracy", "wilson_ci", "boxed_rate", "token_limit_rate")}
        hashes[split] = {name: sha(directory/name) for name in ("manifest.json", "items.jsonl", "result.json")}
        diagnostics[benchmark] = {"mean_generated_tokens": statistics.mean(it["generated_tokens"] for it in r["items"]),
                                  "median_generated_tokens": statistics.median(it["generated_tokens"] for it in r["items"])}
    assert set(result["comparisons"]) == set(read(LOCK)["configuration"]["primary_family"])
    for key, value in holm({k: v["p_value"] for k, v in result["comparisons"].items()}).items():
        result["comparisons"][key]["study_holm_p_value"] = value
    def confirmed(comparators):
        return [b for b in ("math", "gsm8k") if all(
            result["comparisons"][f"{b}_svd_vs_{m}"]["mean_diff_pp"] > 0 and
            result["comparisons"][f"{b}_svd_vs_{m}"]["study_holm_p_value"] < .05 for m in comparators)]
    result.update({"status": "completed_learned_basis_control_study",
        "primary_family": read(LOCK)["configuration"]["primary_family"],
        "confirmed_benchmarks": confirmed(("baseline", "random")),
        "confirmed_against_all_three": confirmed(("baseline", "random", "math_basis")),
        "learned_control_diagnostics": diagnostics,
        "learned_control_audit": {"passed": True, "n_responses_regraded": sum(n for _, n, _ in SPLITS.values()), "artifact_sha256": hashes,
            "original_study_sha256": sha(OUT/"summary_two_benchmark.json"), "execution_lock_sha256": sha(LOCK)}})
    write_json(OUT / "summary_learned_control.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("benchmarks", "learned_control_audit")}, indent=2), flush=True)


def run_split(split):
    env = os.environ.copy()
    env.update({"PATH": str(ROOT/".venv/bin")+os.pathsep+env["PATH"], "OMP_NUM_THREADS": "2",
                "TOKENIZERS_PARALLELISM": "false", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
    with (OUT/f"math_basis_{split}.log").open("a", buffering=1) as handle:
        r = subprocess.run([str(ROOT/".venv/bin/python3"), __file__, "evaluate", "--split", split],
                           cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    print(f"Learned control {split}: exit {r.returncode}", flush=True)
    return r.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train", "lock", "merge", "evaluate", "run", "analyze"])
    parser.add_argument("--split", choices=list(SPLITS))
    args = parser.parse_args()
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Export HF_TOKEN before running scripts")
    if args.command == "train": train()
    elif args.command == "lock": lock()
    elif args.command == "merge": merge()
    elif args.command == "evaluate":
        if args.split is None: parser.error("evaluate requires --split")
        evaluate(args.split)
    elif args.command == "analyze": analyze()
    else:
        verify_lock()
        verify_checkpoint()
        with ThreadPoolExecutor(max_workers=2) as pool:
            codes = list(pool.map(run_split, SPLITS))
        if any(codes): raise RuntimeError(f"Incomplete learned control: {codes}")
        analyze()


if __name__ == "__main__":
    main()
