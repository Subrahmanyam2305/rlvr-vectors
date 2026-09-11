"""Compare the published pi1 training prompt with selected problem inputs."""
import hashlib
import json
import os
from pathlib import Path
import re

import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/transfer_calibration"
OUT = ROOT / "outputs/transfer_calibration"
REPO = "ypwang61/One-Shot-RLVR-Datasets"
REVISION = "5d37ffc0b9f44f454da37fe7d76c82c82e4a979f"
FILENAME = "data/pi1-00000-of-00001.parquet"


def normalize(text):
    text = re.sub(r"\s*Let's think step by step.*$", "", text, flags=re.I)
    return re.sub(r"[^a-z0-9]", "", text.lower())


def main():
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("Export HF_TOKEN before running scripts")
    path = Path(hf_hub_download(REPO, FILENAME, repo_type="dataset", revision=REVISION))
    records = pd.read_parquet(path).to_dict("records")
    prompts = {message["content"] for row in records for message in row["prompt"]
               if message["role"] == "user"}
    assert len(records) == 128 and len(prompts) == 1
    normalized = {normalize(p) for p in prompts}
    assert all(normalized)
    comparisons = {}
    for split in ("train", "dev_loss", "fresh_test", "math500"):
        target = ROOT / "data/math500.json" if split == "math500" else DATA / f"{split}.json"
        data = json.loads(target.read_text())
        assert isinstance(data, list)
        if split == "math500":
            assert len(data) == 500
        matches, keyword_matches = [], []
        for p in data:
            key = hashlib.sha256(re.sub(r"\s+", "", p["problem"]).encode()).hexdigest()
            if normalize(p["problem"]) in normalized:
                matches.append(key)
            words = p["problem"].lower()
            if "wind" in words and "sail" in words:
                keyword_matches.append(key)
        comparisons[split] = {"n": len(data), "normalized_matches": matches,
                              "wind_and_sail_matches": keyword_matches}
    result = {
        "dataset": REPO, "revision": REVISION, "file": FILENAME,
        "source_file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "n_training_rows": len(records), "n_unique_user_prompts": len(prompts),
        "source_normalized_hashes": [hashlib.sha256(s.encode()).hexdigest() for s in sorted(normalized)],
        "normalization": "Remove appended Let's think step by step instruction, lowercase, retain alphanumeric characters only.",
        "comparisons": comparisons,
        "scope": "Prompt-content audit only; does not inspect generated test outcomes or rule out semantic duplicates or pretraining contamination.",
    }
    (OUT / "source_training_overlap_audit.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
