"""Audit fixed input/training lengths without reading generated test responses."""
from collections import Counter
import json
import os
import statistics

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from shared_eval import make_prompt
from transfer_calibration import DATA, OUT, MODELS, write_json


def main():
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Export HF_TOKEN before running scripts")
    path = snapshot_download(MODELS["target"], local_files_only=True,
                             allow_patterns=["*.json", "*.safetensors", "*.txt"])
    tok = AutoTokenizer.from_pretrained(path)
    result = {}
    for split in ("train", "dev_loss", "fresh_test"):
        data = json.loads((DATA / f"{split}.json").read_text())
        lengths, truncated, completed = [], [], []
        differing_special_token_prompts = 0
        for p in data:
            prompt = make_prompt(tok, p["problem"])
            ids = tok(prompt, add_special_tokens=False)["input_ids"]
            runtime_ids = tok(prompt)["input_ids"]
            differing_special_token_prompts += ids != runtime_ids
            lengths.append(len(runtime_ids))
            if split != "fresh_test":
                solution_ids = tok(p["solution"]+tok.eos_token,
                                   add_special_tokens=False)["input_ids"]
                if len(ids) + len(solution_ids) > 1536:
                    truncated.append(p["problem_id"])
                completed.append(max(0, min(len(solution_ids), 1536-len(ids))))
        result[split] = {
            "n": len(data), "prompt_max_tokens": max(lengths),
            "prompt_median_tokens": statistics.median(lengths),
            "input_truncated_at_2048": sum(n > 2048 for n in lengths),
            "default_vs_no_special_token_prompt_differences": differing_special_token_prompts,
            "types": dict(Counter(p["type"] for p in data)),
            "levels": dict(Counter(p["level"] for p in data)),
        }
        if completed:
            result[split].update({
                "training_sequences_truncated_at_1536": len(truncated),
                "truncated_training_problem_ids": truncated,
                "examples_without_completion_tokens": sum(n == 0 for n in completed),
                "retained_completion_tokens": sum(completed),
                "median_retained_completion_tokens": statistics.median(completed),
            })
    result["scope"] = "Input and supervised-training length audit only; no generated fresh-test outcomes read or used."
    write_json(OUT / "data_length_audit.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
