"""Export publication tables from the complete study including the learned control."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/transfer_calibration"


def read(name):
    return json.loads((OUT / name).read_text())


def main():
    assert (ROOT / 'outputs/teacher_trace_calibration/development_decision.json').exists(), 'Preserve original GSM8K blinding until final development decision'
    precision = read('gradient_precision/audit.json')
    study = read("summary_learned_control.json")
    math_audit = read("confirmation_audit.json")
    numerics = read("calibration_numerics_audit.json")
    numerics["math_basis"] = read("math_basis_numerics_audit.json")
    assert study["status"] == "completed_learned_basis_control_study"
    assert math_audit["passed"] and study["benchmarks"]["gsm8k"]["audit"]["passed"]
    assert study["learned_control_audit"]["passed"]
    assert len(study["comparisons"]) == 6
    assert hashlib.sha256((OUT / "summary_two_benchmark.json").read_bytes()).hexdigest() == study["learned_control_audit"]["original_study_sha256"]
    assert hashlib.sha256((OUT / "summary_fresh_test_vllm.json").read_bytes()).hexdigest() == math_audit["summary_sha256"]
    names = {"baseline": "Target baseline", "svd": "Calibrated RLVR basis",
             "random": "Trained random basis", "fixed": "Fixed RLVR transfer (c=1)",
             "math_basis": "Trained mathematical basis"}
    lines = ["# Completed transfer study: publication tables", "",
             "Source: `summary_learned_control.json`; primary inference uses Holm over six contrasts.", ""]
    for benchmark, n in (("math", 1000), ("gsm8k", 1319)):
        summary = study["benchmarks"][benchmark]
        assert all(r["total"] == n for r in summary["results"].values())
        lines += [f"## {benchmark.upper()} (n={n})", "",
                  "| Method | Correct | Accuracy | Wilson 95% CI | Boxed | Token limit |",
                  "|---|---:|---:|---:|---:|---:|"]
        for mode in ("baseline", "random", "math_basis", "fixed", "svd"):
            if mode not in summary["results"]:
                continue
            r = summary["results"][mode]
            lo, hi = r["wilson_ci"]
            lines.append(f"| {names[mode]} | {r['correct']}/{n} | {r['accuracy']:.2f}% | "
                         f"[{lo:.2f}, {hi:.2f}]% | {100*r['boxed_rate']:.2f}% | "
                         f"{100*r['token_limit_rate']:.2f}% |")
        lines += ["", "| Contrast | Gains | Regressions | Difference | Paired 95% CI | Exact p | Study Holm p |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for mode in ("baseline", "random", "math_basis", "fixed"):
            key = f"svd_vs_{mode}"
            if key not in summary["comparisons"]:
                continue
            r = summary["comparisons"][key]
            adjusted = (f"{study['comparisons'][f'{benchmark}_{key}']['study_holm_p_value']:.4g}"
                        if mode != "fixed" else "Secondary; unadjusted")
            lines.append(f"| SVD − {names[mode].lower()} | {r['gained']} | {r['lost']} | "
                         f"{r['mean_diff_pp']:+.2f} pp | [{r['ci_low_pp']:.2f}, {r['ci_high_pp']:.2f}] pp | "
                         f"{r['p_value']:.4g} | {adjusted} |")
        lines += ["", "Bootstrap intervals are pointwise, not simultaneous; 10,000 resamples, seed 42.", ""]
    lines += ["## Development numerical audit", "",
              f"Baseline development NLL: {numerics['baseline_dev_nll']:.9f}.", "",
              "| Condition | Adapter NLL | Merged NLL | Merge change | Verified saved tensors |",
              "|---|---:|---:|---:|---:|"]
    for mode in ("svd", "random", "math_basis", "fixed"):
        r = numerics[mode]
        assert r["all_saved_tensors_exactly_match_reconstructed_intervention"]
        lines.append(f"| {names[mode]} | {r['adapter_dev_nll']:.9f} | {r['merged_dev_nll']:.9f} | "
                     f"{r['merge_nll_change']:+.9f} | {r['n_saved_tensors_verified']} |")
    lines += ["", "Original unscaled FP16 diagnostic (preserved for comparison with the precision audit below):", "",
              "| Basis | Unit-Frobenius gradient projection norm | Intended update norm | Descent cosine | Initial derivative along selected update |",
              "|---|---:|---:|---:|---:|"]
    for mode in ("svd", "random", "math_basis"):
        g = numerics[mode]["initial_gradient"]
        lines.append(f"| {names[mode]} | {g['unit_frobenius_projected_gradient_norm']:.6g} | "
                     f"{g['selected_intended_weight_frobenius_norm']:.6g} | "
                     f"{g['selected_weight_space_descent_cosine']:.6g} | "
                     f"{g['first_order_loss_change_along_selected_coefficients']:.6g} |")
    lines += ["", "Post-confirmation numerical audit, same 64 development examples and zero-update target:", "",
              "| Basis | Norm at loss scale 1024 | Norm at loss scale 4096 | Relative vector change, 1024 vs 4096 | Relative vector change, unscaled vs 4096 |",
              "|---|---:|---:|---:|---:|"]
    for mode in ('svd', 'random', 'math_basis'):
        r = precision['results'][mode]
        c = precision['comparisons'][mode]
        lines.append(f"| {names[mode]} | {r['1024']['unit_frobenius_projected_gradient_norm']:.7g} | "
                     f"{r['4096']['unit_frobenius_projected_gradient_norm']:.7g} | "
                     f"{c['relative_vector_difference_1024_vs_4096']:.7g} | "
                     f"{c['relative_vector_difference_original_unscaled_vs_4096']:.7g} |")
    lines += ["", "Gradient measurements use only the 64 development examples and the zero-update target; "
              "they do not establish finite-step accuracy or causal transfer.", "",
              "Benchmarks beating baseline and random under the six-test correction: "
              + (", ".join(study["confirmed_benchmarks"]) or "none") + ".", "",
              "Benchmarks additionally beating the learned mathematical basis: "
              + (", ".join(study["confirmed_against_all_three"]) or "none") + ".", ""]
    path = OUT / "publication_tables.md"
    path.write_text("\n".join(lines))
    print(path)


if __name__ == "__main__":
    main()
