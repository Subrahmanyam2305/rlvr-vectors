"""Synthetic paired outcomes check the expanded family's distinct claim levels."""
import contextlib
import copy
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import learned_basis_control as study
from analyze_transfer_calibration import paired, holm
from shared_eval import wilson_ci
from transfer_calibration import digest, write_json


class ExpandedAnalysisChecks(unittest.TestCase):
    def test_equal_learned_control_prevents_superiority_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            family = [f"{b}_svd_vs_{m}" for b in ("math", "gsm8k")
                      for m in ("baseline", "random", "math_basis")]
            lock = out / "execution_lock.json"
            write_json(lock, {"configuration": {"primary_family": family}, "synthetic_fixture": True})
            provenance = {"mode": "math_basis", "synthetic_fixture": True}
            original = {"status": "completed_two_benchmark_study", "benchmarks": {}, "comparisons": {}}
            splits = {}
            for split, benchmark in (("fresh_test", "math"), ("gsm8k", "gsm8k")):
                data = [{"problem_id": f"{benchmark}_{i}", "answer": "1"} for i in range(20)]
                data_path = out / f"{split}_data.json"
                write_json(data_path, data)
                splits[split] = (data_path, 20, benchmark)
                masks = {"baseline": [i < 10 and benchmark == "math" for i in range(20)],
                         "random": [False]*20, "svd": [True]*20,
                         "math_basis": [benchmark == "math"]*20}
                if benchmark == "math": masks["fixed"] = masks["baseline"]
                runs, hashes = {}, {}
                for mode, mask in masks.items():
                    path = out / f"{split}_{mode}_vllm"
                    path.mkdir()
                    items = [{"idx": i, "problem_id": p["problem_id"], "gold": "1",
                              "pred": "1" if mask[i] else "2", "correct": mask[i],
                              "response": r"\boxed{1}" if mask[i] else r"\boxed{2}",
                              "has_boxed": True, "generated_tokens": 4, "hit_token_limit": False}
                             for i, p in enumerate(data)]
                    correct = sum(mask)
                    r = {"mode": mode, "split": split, "correct": correct, "total": 20,
                         "accuracy": 100*correct/20, "wilson_ci": list(wilson_ci(correct, 20)),
                         "boxed_rate": 1., "token_limit_rate": 0., "items": items}
                    write_json(path / "result.json", r)
                    hashes[mode] = {"result.json": study.sha(path / "result.json")}
                    runs[mode] = r
                    if mode == "math_basis":
                        import json
                        (path / "items.jsonl").write_text("".join(json.dumps(it)+"\n" for it in items))
                        write_json(path / "manifest.json", {"mode": mode, "split": split,
                            **study.GENERATION, "dataset_sha256": digest(data),
                            "intervention": provenance, "execution_lock_sha256": study.sha(lock)})
                comparisons = {f"svd_vs_{m}": paired(runs[m], runs["svd"]) for m in ("baseline", "random")}
                summary = {"results": {m: {k: r[k] for k in ("correct", "total", "accuracy", "wilson_ci", "boxed_rate", "token_limit_rate")}
                                       for m, r in runs.items() if m != "math_basis"},
                           "comparisons": comparisons}
                if benchmark == "gsm8k":
                    summary["audit"] = {"passed": True, "artifact_sha256": hashes}
                    write_json(out / "summary_gsm8k_vllm.json", summary)
                else:
                    write_json(out / "summary_fresh_test_vllm.json", summary)
                    write_json(out / "confirmation_audit.json", {"passed": True, "artifact_sha256": hashes,
                        "summary_sha256": study.sha(out / "summary_fresh_test_vllm.json")})
                original["benchmarks"][benchmark] = summary
                for key, value in comparisons.items():
                    original["comparisons"][f"{benchmark}_{key}"] = copy.deepcopy(value)
            for key, p in holm({k: v["p_value"] for k, v in original["comparisons"].items()}).items():
                original["comparisons"][key]["study_holm_p_value"] = p
            write_json(out / "summary_two_benchmark.json", original)
            original_sha = study.sha(out / "summary_two_benchmark.json")
            with patch.object(study, "OUT", out), patch.object(study, "LOCK", lock), \
                 patch.object(study, "SPLITS", splits), patch.object(study, "verify_lock"), \
                 patch.object(study, "verify_checkpoint"), patch.object(study, "provenance", return_value=provenance), \
                 contextlib.redirect_stdout(io.StringIO()):
                study.analyze()
            result = study.read(out / "summary_learned_control.json")
            self.assertEqual(result["confirmed_benchmarks"], ["math", "gsm8k"])
            self.assertEqual(result["confirmed_against_all_three"], ["gsm8k"])
            self.assertEqual(len(result["comparisons"]), 6)
            self.assertEqual(result["comparisons"]["math_svd_vs_math_basis"]["study_holm_p_value"], 1.)
            self.assertAlmostEqual(result["comparisons"]["math_svd_vs_baseline"]["study_holm_p_value"], .00390625)
            self.assertEqual(result["learned_control_audit"]["n_responses_regraded"], 40)
            self.assertEqual(study.sha(out / "summary_two_benchmark.json"), original_sha)


if __name__ == "__main__":
    unittest.main()
