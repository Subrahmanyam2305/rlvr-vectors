"""Historical behavioral plots using saved paired outcomes, never synthetic CIs."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shared_eval import bootstrap_ci, mcnemar_test
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os

OUTDIR = os.path.dirname(os.path.abspath(__file__))


def draw_forest(ax, labels, deltas, ci_lo, ci_hi, pvals,
                title, highlight_pair=None, direct_contrast=None):
    """Generic forest plot on a given axes."""
    n = len(labels)
    y_pos = np.arange(n, 0, -1)

    colors = []
    for i in range(n):
        if highlight_pair and i in highlight_pair:
            colors.append("#c62828")
        elif pvals[i] < 0.05:
            colors.append("#2e7d32")
        else:
            colors.append("#1565c0")

    for i in range(n):
        ax.plot([ci_lo[i], ci_hi[i]], [y_pos[i], y_pos[i]],
                color=colors[i], linewidth=2, solid_capstyle="round")
        ax.plot(deltas[i], y_pos[i], "o", color=colors[i], markersize=8,
                markeredgecolor="white", markeredgewidth=1, zorder=5)
        p_str = f"p={pvals[i]:.3f}" if pvals[i] < 1.0 else "p=1.0"
        ax.text(ci_hi[i] + 0.3, y_pos[i],
                f"{deltas[i]:+.2f} pp  ({p_str})",
                va="center", fontsize=9, color=colors[i])

    ax.axvline(0, color="black", linewidth=1, linestyle="-", zorder=0)
    ax.axvspan(-15, 0, alpha=0.03, color="red")
    ax.axvspan(0, 15, alpha=0.03, color="green")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_ylim(-.2 if direct_contrast else .4, n + .6)
    ax.set_xlabel(r"$\Delta$ accuracy vs baseline (pp)", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.2)

    if direct_contrast:
        ax.text(0.98, 0.02, direct_contrast, transform=ax.transAxes,
                fontsize=9, ha="right", va="bottom",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff3e0",
                          edgecolor="#e65100", alpha=0.9))


def draw():
    historical = json.loads((ROOT / "outputs/historical_statistics_audit.json").read_text())
    mediation = json.loads((ROOT / "outputs/gate_mediation_results.json").read_text())
    baseline = json.loads((ROOT / "outputs/items_baseline_test.json").read_text())
    ca = [bool(x["correct"]) for x in baseline["items"]]
    assert len(ca) == 400 and sum(ca) == 185
    gate_stats = {}
    for key, result in mediation["results"].items():
        if key == "baseline":
            continue
        cb = result["item_correct"]
        assert len(cb) == 400 and sum(cb) == result["correct"]
        stats = {**mcnemar_test(ca, cb), **bootstrap_ci(ca, cb)}
        assert stats == mediation["paired_stats"][key], key
        gate_stats[key] = stats
    direct = {**mcnemar_test(mediation["results"]["shuffled"]["item_correct"],
                            mediation["results"]["src_replay"]["item_correct"]),
              **bootstrap_ci(mediation["results"]["shuffled"]["item_correct"],
                             mediation["results"]["src_replay"]["item_correct"])}
    (ROOT / "outputs/historical_gate_statistics_audit.json").write_text(
        json.dumps({"against_baseline": gate_stats, "matched_vs_shuffled": direct,
                    "scope": "Historical development outcomes in the original fixed problem order; no new test outcomes."},
                   indent=2) + "\n")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 1.3]})

    # --- Panel A: Primary results (Table 1) ---
    labels_1 = [
        "Mean-difference\n" + r"($\alpha$=0.01)",
        "SVD top-5\n" + r"($\alpha$=1.5, K=5)",
        "SVD full\n" + r"($\alpha$=1.5)",
        "Full-delta transfer\n(o_proj + down_proj)",
    ]
    keys_1 = ["items_test_meandiff_a0.01.json", "items_test_svd_top5_a1.5.json",
              "items_test_svd_full_a1.5.json", "items_scope_weight_transfer.json"]
    deltas_1 = [historical[k]["interval"]["mean_diff_pp"] for k in keys_1]
    ci_lo_1 = [historical[k]["interval"]["ci_low_pp"] for k in keys_1]
    ci_hi_1 = [historical[k]["interval"]["ci_high_pp"] for k in keys_1]
    pvals_1 = [historical[k]["paired"]["p_value"] for k in keys_1]

    draw_forest(ax1, labels_1, deltas_1, ci_lo_1, ci_hi_1, pvals_1,
                "A. Historical Steering (n=400)")

    # --- Panel B: Gate mediation (Table 2) ---
    labels_2 = [
        "Mean-diff ref\n" + r"($\alpha$=0.05)",
        "Natural\n" + r"$v^\top x_{\mathrm{tgt}}$",
        "Magnitude-corrected",
        "Global const\n(src mean)",
        "Shuffled source-base\nprompt mean",
        "Matched source-base\nprompt mean",
        "Global const\n(src RMS)",
        "Negated\n" + r"$-v^\top x_{\mathrm{tgt}}$",
    ]
    keys_2 = ["meandiff_ref", "natural", "corrected", "src_mean", "shuffled",
              "src_replay", "src_rms", "negated"]
    deltas_2 = [gate_stats[k]["mean_diff_pp"] for k in keys_2]
    ci_lo_2 = [gate_stats[k]["ci_low_pp"] for k in keys_2]
    ci_hi_2 = [gate_stats[k]["ci_high_pp"] for k in keys_2]
    pvals_2 = [gate_stats[k]["p_value"] for k in keys_2]
    direct_note = (f"Matched − shuffled: {direct['mean_diff_pp']:+.2f} pp, "
                   f"p={direct['p_value']:.1f}")

    highlight = {4, 5}
    draw_forest(ax2, labels_2, deltas_2, ci_lo_2, ci_hi_2, pvals_2,
                "B. Historical Gate Mediation (n=400)",
                highlight_pair=highlight,
                direct_contrast=direct_note)

    fig.tight_layout(w_pad=3)
    path = os.path.join(OUTDIR, "fig4_5_behavioral_results.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved {path}")
    plt.close(fig)

    # Also save individual panels
    for panel_name, labels, deltas, ci_lo, ci_hi, pvals, title, hp, dc in [
        ("fig4_primary_forest", labels_1, deltas_1, ci_lo_1, ci_hi_1, pvals_1,
         "Historical Steering (n=400)", None, None),
        ("fig5_mediation_forest", labels_2, deltas_2, ci_lo_2, ci_hi_2, pvals_2,
         "Historical Gate Mediation (n=400)", highlight, direct_note),
    ]:
        fig2, ax = plt.subplots(figsize=(7, 4.5))
        draw_forest(ax, labels, deltas, ci_lo, ci_hi, pvals, title,
                    highlight_pair=hp, direct_contrast=dc)
        fig2.tight_layout()
        p = os.path.join(OUTDIR, f"{panel_name}.png")
        fig2.savefig(p, dpi=200, bbox_inches="tight")
        print(f"Saved {p}")
        plt.close(fig2)


if __name__ == "__main__":
    draw()
