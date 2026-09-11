"""Target-calibrated RLVR singular components, with resumable paired evaluation.

Only one scalar per transferred rank-one matrix is optimized. Source singular
directions and all target weights stay frozen. This is supervised calibration,
not training-free steering. See research_protocol.md for the fixed experiment.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from shared_eval import (answers_match, extract_boxed, make_prompt,
                         load_math500_split, mcnemar_test, bootstrap_ci, wilson_ci)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "transfer_calibration"
DATA = ROOT / "data" / "transfer_calibration"
MODELS = {
    "target": "Qwen/Qwen2.5-1.5B-Instruct",
    "source": "Qwen/Qwen2.5-Math-1.5B",
    "teacher": "ypwang61/One-Shot-RLVR-Qwen2.5-Math-1.5B-pi1",
}
SEED = 20260910


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def problem_id(problem):
    # Conservative whitespace normalization catches MATH500 formatting changes.
    return hashlib.sha256(re.sub(r"\s+", "", problem).encode()).hexdigest()


def reference_answer(solution):
    """Accept MATH's occasional unbraced boxes without changing model grading."""
    normalized = solution.replace("\\fbox{", "\\boxed{")
    answer = extract_boxed(normalized)
    if answer:
        return answer
    # Official MATH solutions occasionally use e.g. '$\\boxed 2$'.
    match = re.search(r"\\boxed\s+([^$\n]+)\$", normalized)
    return match.group(1).strip() if match else ""


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)


def load_model(role="target"):
    path = snapshot_download(MODELS[role], local_files_only=True,
                             allow_patterns=["*.json", "*.safetensors", "*.txt"])
    print(f"Loading {role}: {path}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.float16, attn_implementation="sdpa").to("cuda")
    tok = AutoTokenizer.from_pretrained(path)
    tok.pad_token = tok.eos_token
    model.eval()
    return model, tok, Path(path).name


def prepare_data():
    """Freeze data identities before observing any new evaluation outcomes."""
    if (DATA / "manifest.json").exists():
        print("Data already prepared; keeping frozen splits.", flush=True)
        return
    import pandas as pd
    repo = "EleutherAI/hendrycks_math"
    info = HfApi().dataset_info(repo)
    files = sorted(x.rfilename for x in info.siblings if x.rfilename.endswith(".parquet"))
    excluded = {problem_id(p["problem"]) for p in load_math500_split("all")}
    rows = {"train": [], "test": []}
    removed = {"train": 0, "test": 0}
    missing_reference = []
    seen = set(excluded)
    for filename in files:
        split = "train" if "/train-" in filename else "test" if "/test-" in filename else None
        if split is None:
            continue
        path = hf_hub_download(repo, filename, repo_type="dataset", revision=info.sha)
        for row in pd.read_parquet(path).to_dict("records"):
            key = problem_id(row["problem"])
            if key in seen:
                removed[split] += 1
                continue
            answer = reference_answer(row["solution"])
            if not answer:
                missing_reference.append({"problem_id": key, "dataset_file": filename})
                continue
            seen.add(key)
            rows[split].append({**row, "answer": answer, "problem_id": key,
                                "dataset_file": filename})
    # Hash ordering is stable and independent of labels, difficulty and results.
    for split in rows:
        rows[split].sort(key=lambda p: digest([SEED, p["problem_id"]]))
    assert len(rows["train"]) >= 320 and len(rows["test"]) >= 1000
    splits = {"train": rows["train"][:256], "dev_loss": rows["train"][256:320],
              "fresh_test": rows["test"][:1000]}
    for name, records in splits.items():
        write_json(DATA / f"{name}.json", records)
    write_json(DATA / "manifest.json", {
        "dataset": repo, "revision": info.sha, "seed": SEED,
        "excluded_all_math500": True, "removed_overlap_or_duplicate": removed,
        "excluded_unparseable_reference": missing_reference,
        "counts_after_exclusions": {s: len(v) for s, v in rows.items()},
        "splits": {s: {"n": len(v), "sha256": digest(v),
                       "problem_ids": [p["problem_id"] for p in v]} for s, v in splits.items()},
    })
    print("Frozen data:", {s: len(v) for s, v in splits.items()}, "excluded", removed, flush=True)


def prepare_vectors():
    """Factor the existing rounded rank-one delta matrices without another SVD."""
    path = OUT / "rank1_factors.pt"
    if path.exists():
        return
    raw = torch.load(ROOT / "outputs/rank1_vectors.pt", map_location="cpu",
                     mmap=True, weights_only=True)
    factors, errors = {}, {}
    for name, value in raw.items():
        if not name.startswith("model.layers.") or value.ndim != 2:
            continue
        delta = value.to("cuda", dtype=torch.float32)
        j = delta.square().sum(0).argmax()
        u = delta[:, j].clone()
        u /= u.norm()
        sv = delta.T @ u
        sigma = sv.norm()
        v = sv / sigma
        residual = float((delta - sigma * torch.outer(u, v)).norm() / delta.norm())
        if residual > 0.002:
            raise ValueError(f"Cached delta is not rank one: {name}, residual={residual}")
        factors[name[:-7]] = {"u": u.cpu(), "v": v.cpu(), "sigma": float(sigma)}
        errors[name] = residual
        del delta
    assert len(factors) == 196
    torch.save(factors, path)
    write_json(OUT / "factorization.json", {
        "source": "outputs/rank1_vectors.pt", "n_projections": len(factors),
        "note": "Factorization of cached FP16 rank-one approximations; small rounding residual retained in report.",
        "relative_residuals": errors,
    })
    print(f"Saved {len(factors)} factors; max relative error {max(errors.values()):.6g}", flush=True)


class CalibratedLinear(nn.Module):
    def __init__(self, base, factors, random_basis=False, generator=None):
        super().__init__()
        self.base = base
        u, v = factors["u"].clone(), factors["v"].clone()
        if random_basis:
            u = torch.randn(u.shape, generator=generator)
            v = torch.randn(v.shape, generator=generator)
            u /= u.norm()
            v /= v.norm()
        self.register_buffer("u", u.to(base.weight))
        self.register_buffer("v", v.to(base.weight))
        self.sigma = factors["sigma"]
        self.coefficient = nn.Parameter(torch.zeros((), device=base.weight.device))

    def forward(self, x):
        y = self.base(x)
        gate = torch.nn.functional.linear(x, self.v[None])
        # Casting the scalar is differentiable; frozen factors receive no grads.
        return y + (gate * (self.coefficient * self.sigma).to(x.dtype)) * self.u


def attach(model, random_basis=False):
    factors = torch.load(OUT / "rank1_factors.pt", weights_only=True)
    model.requires_grad_(False)
    adapters = {}
    generator = torch.Generator().manual_seed(SEED)
    for name in sorted(factors):
        base = model.get_submodule(name)
        adapter = CalibratedLinear(base, factors[name], random_basis, generator)
        parent, child = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), child, adapter)
        adapters[name] = adapter
    return adapters


def coefficients(adapters):
    return {name: float(a.coefficient.detach()) for name, a in adapters.items()}


def set_coefficients(adapters, values):
    with torch.no_grad():
        for name, a in adapters.items():
            a.coefficient.fill_(values[name] if isinstance(values, dict) else values)


def merge_adapters(model, adapters):
    """Merge into fresh target weights once, for ordinary fast generation."""
    with torch.no_grad():
        for name, a in adapters.items():
            delta = (float(a.coefficient) * a.sigma) * torch.outer(a.u.float(), a.v.float())
            a.base.weight.add_(delta.to(a.base.weight))
            parent, child = name.rsplit(".", 1)
            setattr(model.get_submodule(parent), child, a.base)


def encode_training(tok, records):
    encoded = []
    for p in records:
        prompt = tok(make_prompt(tok, p["problem"]), add_special_tokens=False)["input_ids"]
        solution = tok(p["solution"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        # Training truncation is separate from the fixed 1024-token generation budget.
        ids = (prompt + solution)[:1536]
        if len(ids) <= len(prompt):
            continue
        labels = [-100] * len(prompt) + ids[len(prompt):]
        encoded.append({"input_ids": torch.tensor([ids], device="cuda"),
                        "labels": torch.tensor([labels], device="cuda")})
    return encoded


@torch.no_grad()
def completion_loss(model, encoded):
    model.eval()
    losses = []
    for item in encoded:
        losses.append(float(model(**item, use_cache=False).loss))
    return float(np.mean(losses))


def train(mode, epochs=2):
    destination = OUT / f"fit_{mode}.json"
    if destination.exists():
        print(f"Fit exists: {destination}", flush=True)
        return
    seed_all()
    started = time.monotonic()
    model, tok, revision = load_model()
    adapters = attach(model, random_basis=(mode == "random"))
    params = [a.coefficient for a in adapters.values()]
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 196
    train_records = json.loads((DATA / "train.json").read_text())
    dev_records = json.loads((DATA / "dev_loss.json").read_text())
    encoded = encode_training(tok, train_records)
    dev = encode_training(tok, dev_records)
    optimizer = torch.optim.Adam(params, lr=0.05)
    # Non-reentrant checkpointing preserves gradients to scalar interventions.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    history = [{"epoch": 0, "dev_loss": completion_loss(model, dev),
                "coefficients": coefficients(adapters)}]
    print(f"{mode}: initial dev loss {history[-1]['dev_loss']:.4f}", flush=True)
    order = list(range(len(encoded)))
    for epoch in range(1, epochs + 1):
        random.Random(SEED + epoch).shuffle(order)
        model.train()
        epoch_losses = []
        optimizer.zero_grad()
        for position, i in enumerate(order):
            loss = model(**encoded[i], use_cache=False).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite {mode} loss")
            # Equal example weighting; the final group is full (256 mod 4 = 0).
            (loss / 4).backward()
            epoch_losses.append(float(loss.detach()))
            if (position + 1) % 4 == 0 or position + 1 == len(order):
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                with torch.no_grad():
                    for p in params:
                        p.clamp_(-4, 4)
                optimizer.zero_grad()
            if (position + 1) % 32 == 0:
                print(f"{mode} epoch {epoch} [{position+1}/{len(order)}] "
                      f"loss={np.mean(epoch_losses[-32:]):.4f} grad={float(norm):.4f}", flush=True)
        val_loss = completion_loss(model, dev)
        history.append({"epoch": epoch, "train_loss": float(np.mean(epoch_losses)),
                        "dev_loss": val_loss, "coefficients": coefficients(adapters)})
        write_json(OUT / f"fit_{mode}_progress.json", history)
        print(f"{mode} epoch {epoch}: dev loss={val_loss:.4f}", flush=True)
    # Select only by independent development completion loss, including zero update.
    selected = min(history, key=lambda h: (h["dev_loss"], h["epoch"]))
    write_json(destination, {"mode": mode, "model_revision": revision,
                            "train_sha256": digest(train_records), "n_train": len(encoded),
                            "n_dev": len(dev), "seed": SEED, "lr": 0.05,
                            "epochs": epochs, "trainable_scalars": 196,
                            "elapsed_seconds": time.monotonic() - started,
                            "torch": torch.__version__,
                            "transformers": __import__("transformers").__version__,
                            "factor_sha256": hashlib.sha256((OUT / "rank1_factors.pt").read_bytes()).hexdigest(),
                            "selection": "minimum dev completion NLL, tie to earliest epoch",
                            "selected": selected, "history": history})
    del model, adapters, optimizer, encoded, dev
    gc.collect()
    torch.cuda.empty_cache()


def evaluate_run(mode, split):
    problems = (load_math500_split("val") if split == "val" else
                json.loads((DATA / "fresh_test.json").read_text()))
    for p in problems:
        p.setdefault("problem_id", problem_id(p["problem"]))
    directory = OUT / f"{split}_{mode}"
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "result.json").exists():
        return json.loads((directory / "result.json").read_text())
    role = "target" if mode not in ("teacher", "source") else mode
    model, tok, revision = load_model(role)
    intervention = None
    if mode in ("svd", "random", "fixed"):
        adapters = attach(model, random_basis=(mode == "random"))
        if mode == "fixed":
            intervention = {"coefficient": 1.0}
            set_coefficients(adapters, 1.)
        else:
            intervention = json.loads((OUT / f"fit_{mode}.json").read_text())
            set_coefficients(adapters, intervention["selected"]["coefficients"])
        merge_adapters(model, adapters)
        del adapters
    metadata = {"mode": mode, "split": split, "model": MODELS[role], "revision": revision,
                "dataset_sha256": digest(problems), "n": len(problems),
                "max_new_tokens": 1024, "batch_size": 1, "do_sample": False,
                "dtype": "float16", "attention": "sdpa", "intervention": intervention,
                "torch": torch.__version__, "transformers": __import__("transformers").__version__}
    metadata["generation_config"] = model.generation_config.to_dict()
    manifest_path = directory / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != metadata:
        raise ValueError("Resume manifest mismatch")
    write_json(manifest_path, metadata)
    item_path = directory / "items.jsonl"
    items = [json.loads(line) for line in item_path.read_text().splitlines()] if item_path.exists() else []
    assert [it["problem_id"] for it in items] == [p["problem_id"] for p in problems[:len(items)]]
    model.eval()
    started = time.monotonic()
    with item_path.open("a", buffering=1) as handle:
        for i in range(len(items), len(problems)):
            p = problems[i]
            inp = tok(make_prompt(tok, p["problem"]), return_tensors="pt",
                      truncation=True, max_length=2048).to("cuda")
            with torch.inference_mode():
                output = model.generate(**inp, max_new_tokens=1024, do_sample=False,
                                        pad_token_id=tok.eos_token_id)
            generated = output[0, inp["input_ids"].shape[1]:]
            response = tok.decode(generated, skip_special_tokens=True)
            pred = extract_boxed(response)
            eos_ids = model.generation_config.eos_token_id
            eos_ids = [eos_ids] if isinstance(eos_ids, int) else eos_ids or []
            item = {"idx": i, "problem_id": p["problem_id"], "gold": p["answer"],
                    "pred": pred, "correct": answers_match(pred, p["answer"]),
                    "has_boxed": bool(pred), "response": response,
                    "generated_tokens": len(generated),
                    "hit_token_limit": len(generated) == 1024 and int(generated[-1]) not in eos_ids,
                    "type": p.get("type"), "level": p.get("level")}
            handle.write(json.dumps(item) + "\n")
            items.append(item)
            if (i+1) % 10 == 0 or i+1 == len(problems):
                print(f"{split}/{mode} [{i+1}/{len(problems)}] "
                      f"acc={np.mean([r['correct'] for r in items])*100:.2f}% "
                      f"boxed={np.mean([r['has_boxed'] for r in items])*100:.1f}% "
                      f"elapsed={time.monotonic()-started:.0f}s", flush=True)
    correct = sum(it["correct"] for it in items)
    result = {"mode": mode, "split": split, "correct": correct, "total": len(items),
              "accuracy": correct / len(items)*100, "wilson_ci": wilson_ci(correct, len(items)),
              "boxed_rate": float(np.mean([it["has_boxed"] for it in items])),
              "token_limit_rate": float(np.mean([it["hit_token_limit"] for it in items])),
              "items": items}
    write_json(directory / "result.json", result)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "train", "evaluate"])
    parser.add_argument("--mode", choices=["baseline", "svd", "random", "fixed", "source", "teacher"], default="svd")
    parser.add_argument("--split", choices=["val", "fresh_test"], default="val")
    args = parser.parse_args()
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Export HF_TOKEN before running scripts")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: run outside the device-restricted sandbox")
    OUT.mkdir(parents=True, exist_ok=True)
    seed_all()
    if args.command == "prepare":
        prepare_vectors()
        prepare_data()
    elif args.command == "train":
        if args.mode not in ("svd", "random"):
            raise ValueError("Training mode must be svd or random")
        train(args.mode)
    else:
        evaluate_run(args.mode, args.split)


if __name__ == "__main__":
    main()
