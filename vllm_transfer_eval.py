"""Optional serial vLLM evaluation for the frozen scalar-transfer experiment.

Uses one request at a time, max_num_seqs=1, max_tokens=1024, and the checkpoint's
repetition penalty. Kept in separate output directories from Transformers runs.
Validate this backend on development data before any fresh-test adoption.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from transfer_calibration import (ROOT, OUT, DATA, MODELS, SEED, attach, load_model,
                                  set_coefficients, merge_adapters, digest, problem_id, write_json)
from shared_eval import (load_math500_split, make_prompt, extract_boxed,
                         answers_match, wilson_ci)


def checkpoint(mode):
    path = Path(snapshot_download(MODELS["target"], local_files_only=True,
                                 allow_patterns=["*.json", "*.safetensors", "*.txt"]))
    if mode == "baseline":
        return path, {"target_revision": path.name}
    fit = (json.loads((OUT / f"fit_{mode}.json").read_text()) if mode != "fixed"
           else {"coefficient": 1.0})
    manifest = {"target_revision": path.name, "mode": mode, "fit": fit,
                "factor_sha256": hashlib.sha256((OUT / "rank1_factors.pt").read_bytes()).hexdigest()}
    destination = OUT / f"merged_{mode}"
    stamp = destination / "intervention.json"
    if stamp.exists():
        if json.loads(stamp.read_text()) != manifest:
            raise ValueError("Merged checkpoint provenance mismatch")
        return destination, manifest
    model, tok, _ = load_model()
    adapters = attach(model, random_basis=(mode == "random"))
    set_coefficients(adapters, fit["selected"]["coefficients"] if mode != "fixed" else 1.)
    merge_adapters(model, adapters)
    model.save_pretrained(destination, safe_serialization=True)
    tok.save_pretrained(destination)
    write_json(stamp, manifest)
    del model, adapters
    gc.collect()
    torch.cuda.empty_cache()
    return destination, manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "svd", "random", "fixed"], default="baseline")
    parser.add_argument("--split", choices=["val", "fresh_test"], default="val")
    args = parser.parse_args()
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Export HF_TOKEN before running scripts")
    torch.set_num_threads(4)
    frozen = None
    if args.split == "fresh_test":
        frozen = json.loads((OUT / "confirmation_lock.json").read_text())["configuration"]
        actual_code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        if actual_code != frozen["code_sha256"][Path(__file__).name]:
            raise ValueError("Confirmation evaluation code changed after lock")
        if hashlib.sha256((DATA / "fresh_test.json").read_bytes()).hexdigest() != frozen["fresh_data_sha256"]:
            raise ValueError("Confirmation data changed after lock")
    path, intervention = checkpoint(args.mode)
    if frozen is not None and intervention != frozen["validation_model_provenance"][args.mode]:
        raise ValueError("Confirmation model differs from validated frozen checkpoint")
    tok = AutoTokenizer.from_pretrained(path)
    generation = json.loads((path / "generation_config.json").read_text())
    penalty = generation.get("repetition_penalty", 1.)
    eos = generation.get("eos_token_id", tok.eos_token_id)
    eos = [eos] if isinstance(eos, int) else eos
    problems = (load_math500_split("val") if args.split == "val" else
                json.loads((DATA / "fresh_test.json").read_text()))
    for p in problems:
        p.setdefault("problem_id", problem_id(p["problem"]))
    if frozen is not None and len(problems) != frozen["n"]:
        raise ValueError("Confirmation sample size changed")
    directory = OUT / f"{args.split}_{args.mode}_vllm"
    directory.mkdir(parents=True, exist_ok=True)
    import vllm
    manifest = {"mode": args.mode, "split": args.split, "backend": "vllm_serial",
                "vllm_version": vllm.__version__, "dtype": "float16", "seed": SEED,
                "intervention": intervention, "n": len(problems),
                "dataset_sha256": digest(problems), "max_new_tokens": 1024,
                "batch_size": 1, "max_num_seqs": 1, "temperature": 0.,
                "repetition_penalty": penalty, "eos_token_ids": eos,
                "prompt_max_length": 2048, "max_model_len": 3072}
    mp = directory / "manifest.json"
    if mp.exists() and json.loads(mp.read_text()) != manifest:
        raise ValueError("Resume manifest mismatch")
    write_json(mp, manifest)
    if (directory / "result.json").exists():
        return
    ip = directory / "items.jsonl"
    items = [json.loads(line) for line in ip.read_text().splitlines()] if ip.exists() else []
    if [x["problem_id"] for x in items] != [p["problem_id"] for p in problems[:len(items)]]:
        raise ValueError("Resume identity mismatch")
    engine = vllm.LLM(model=str(path), dtype="float16", max_model_len=3072,
                      gpu_memory_utilization=0.22, kv_cache_memory_bytes=256 * 1024**2,
                      max_num_seqs=1,
                      max_num_batched_tokens=3072, enable_prefix_caching=False,
                      seed=SEED, generation_config="vllm")
    sampling = vllm.SamplingParams(temperature=0., max_tokens=1024,
                                   repetition_penalty=penalty, stop_token_ids=eos)
    started = time.monotonic()
    with ip.open("a", buffering=1) as handle:
        for i in range(len(items), len(problems)):
            p = problems[i]
            prompt = tok(make_prompt(tok, p["problem"]), truncation=True,
                         max_length=2048)["input_ids"]
            # A singleton request, completed before the next problem is queued.
            generated = engine.generate([{"prompt_token_ids": prompt}], sampling,
                                         use_tqdm=False)[0].outputs[0]
            response = tok.decode(generated.token_ids, skip_special_tokens=True)
            pred = extract_boxed(response)
            item = {"idx": i, "problem_id": p["problem_id"], "gold": p["answer"],
                    "pred": pred, "correct": answers_match(pred, p["answer"]),
                    "has_boxed": bool(pred), "response": response,
                    "generated_tokens": len(generated.token_ids),
                    "hit_token_limit": generated.finish_reason == "length",
                    "type": p.get("type"), "level": p.get("level")}
            handle.write(json.dumps(item) + "\n")
            items.append(item)
            if (i + 1) % 25 == 0 or i + 1 == len(problems):
                # Fresh-test progress deliberately omits interim accuracy.
                print(f"{args.split}/{args.mode}/vllm [{i+1}/{len(problems)}] "
                      f"elapsed={time.monotonic()-started:.0f}s", flush=True)
    correct = sum(it["correct"] for it in items)
    result = {"mode": args.mode, "split": args.split, "backend": "vllm_serial",
              "correct": correct, "total": len(items), "accuracy": 100*correct/len(items),
              "wilson_ci": wilson_ci(correct, len(items)),
              "boxed_rate": float(np.mean([it["has_boxed"] for it in items])),
              "token_limit_rate": float(np.mean([it["hit_token_limit"] for it in items])),
              "elapsed_seconds_excluding_load": time.monotonic()-started, "items": items}
    write_json(directory / "result.json", result)
    print(f"Completed {args.split}/{args.mode}: {correct}/{len(items)}", flush=True)


if __name__ == "__main__":
    main()
