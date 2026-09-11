"""Plot the complete study including the learned control and six-test Holm values."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from transfer_calibration import OUT
from plot_new_experiments import save


def draw(study, benchmark, modes, title, filename):
    summary = study["benchmarks"][benchmark]
    names = {"baseline": "Baseline", "random": "Trained random",
             "fixed": "Fixed transfer", "svd": "Calibrated SVD", "math_basis": "Learned Math basis"}
    colors = {"baseline": "#555555", "random": "#bf7031",
              "fixed": "#8177a4", "svd": "#2563a6", "math_basis": "#2f8a62"}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.4),
                                 gridspec_kw={"width_ratios": [1, 1.25]})
    for y, mode in enumerate(modes):
        r = summary["results"][mode]
        lo, hi = r["wilson_ci"]
        ax.errorbar(r["accuracy"], y, xerr=[[r["accuracy"]-lo], [hi-r["accuracy"]]],
                    fmt="o", color=colors[mode], capsize=4, markersize=6)
        label = f"{r['accuracy']:.1f}%"
        if benchmark == 'gsm8k':
            label += f" · {100*r['boxed_rate']:.1f}% boxed"
        ax.annotate(label, (r["accuracy"], y),
                    xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
    ax.set(yticks=range(len(modes)), yticklabels=[names[m] for m in modes],
           xlabel="Accuracy (%) · Wilson 95% CI\nUnboxed responses count as incorrect", ylim=(-.5, len(modes)-.4))
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    comparators = ["baseline", "random", "math_basis"] + (["fixed"] if "fixed" in modes else [])
    labels = ["SVD − baseline", "SVD − trained random", "SVD − learned Math basis"] + (
        ["SVD − fixed (secondary)"] if "fixed" in modes else [])
    low, high = [], []
    for y, mode in enumerate(comparators):
        key = f"svd_vs_{mode}"
        r = summary["comparisons"][key]
        estimate, lo, hi = r["mean_diff_pp"], r["ci_low_pp"], r["ci_high_pp"]
        low.append(lo)
        high.append(hi)
        bx.errorbar(estimate, y, xerr=[[estimate-lo], [hi-estimate]],
                    fmt="o", color="#2563a6" if mode != "fixed" else "#888888",
                    capsize=4, markersize=6)
        note = (f"Study Holm p={study['comparisons'][f'{benchmark}_{key}']['study_holm_p_value']:.3g}"
                if mode != "fixed" else f"Unadjusted p={r['p_value']:.3g}")
        bx.annotate(note, (estimate, y), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=8.5)
    bx.axvline(0, color="black", linestyle="--", linewidth=.8)
    bx.set(yticks=range(len(comparators)), yticklabels=labels,
           xlabel="Paired accuracy difference (pp) · 95% bootstrap CI",
           ylim=(-.5, len(comparators)-.5),
           xlim=(min(min(low), 0)-2, max(max(high), 0)+2))
    bx.invert_yaxis()
    bx.grid(axis="x", alpha=.2)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    save(fig, filename)


def main():
    study = json.loads((OUT / "summary_learned_control.json").read_text())
    if study["status"] != "completed_learned_basis_control_study" or len(study["comparisons"]) != 6:
        raise ValueError("Expected the completed two-benchmark study")
    expected = {"math": 1000, "gsm8k": 1319}
    for benchmark, n in expected.items():
        if any(r["total"] != n for r in study["benchmarks"][benchmark]["results"].values()):
            raise ValueError(f"Incomplete {benchmark} arm")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42,
                         "svg.fonttype": "none"})
    draw(study, "math", ["baseline", "random", "math_basis", "fixed", "svd"],
         "Original MATH confirmation · 1,000 new problems", "fig8_transfer_confirmation")
    draw(study, "gsm8k", ["baseline", "random", "math_basis", "svd"],
         "Original GSM8K replication · 1,319 problems, no refitting", "fig9_gsm8k_replication")


if __name__ == "__main__":
    main()
