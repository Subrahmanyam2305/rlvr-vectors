"""Publication-format plots from the completed new experiment artifacts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from transfer_calibration import ROOT, OUT


def save(fig, name):
    for directory in (ROOT / "figures", ROOT / "docs/figures"):
        directory.mkdir(exist_ok=True)
        for extension in ("png", "pdf", "svg"):
            fig.savefig(directory / f"{name}.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42,
                         "svg.fonttype": "none"})
    data = json.loads((ROOT / "outputs/spectral_posttraining_control.json").read_text())
    types = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for offset, key, label, color in [(-.18, "rlvr", "RLVR delta", "#2563a6"),
                                     (.18, "instruction_posttraining", "Instruction post-training delta", "#bf7031")]:
        values = [[r[key]["rank1_fraction"] * 100 for r in data["records"]
                   if r["name"].endswith(f".{kind}.weight")] for kind in types]
        plot = ax.boxplot(values, positions=np.arange(7) + offset, widths=.29,
                          patch_artist=True, manage_ticks=False, showfliers=True,
                          medianprops={"color": "black", "linewidth": 1.2},
                          flierprops={"markersize": 3, "markeredgecolor": color})
        for box in plot["boxes"]:
            box.set(facecolor=color, alpha=.65)
        ax.plot([], [], color=color, linewidth=7, label=label)
    ax.set_xticks(np.arange(7), [x.replace("_proj", "") for x in types])
    ax.set_ylabel("Leading singular component energy (%)")
    ax.set_xlabel("Projection type (28 blocks per type)")
    ax.legend(frameon=False)
    ax.set_ylim(0, 95)
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    save(fig, "fig6_posttraining_spectral_control")

    fits = {}
    for mode in ("svd", "random", "math_basis"):
        path = OUT / f"fit_{mode}.json"
        if not path.exists():
            return
        fits[mode] = json.loads(path.read_text())
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.5))
    for mode, label, color in [("svd", "RLVR singular basis", "#2563a6"),
                                ("random", "Random basis", "#bf7031"),
                                ("math_basis", "Mathematical basis", "#47936d")]:
        fit = fits[mode]
        ax.plot([x["epoch"] for x in fit["history"]], [x["dev_loss"] for x in fit["history"]],
                marker="o", label=label, color=color)
        bx.hist(list(fit["selected"]["coefficients"].values()), bins=np.linspace(-4, 4, 17),
                histtype="step", linewidth=1.7, color=color, label=label)
    ax.set(xlabel="Training epoch", ylabel="Development completion NLL", xticks=[0, 1, 2])
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=.2)
    bx.set(xlabel="Selected coefficient", ylabel="Number of projections")
    bx.axvline(0, color="black", linewidth=.8)
    fig.tight_layout()
    save(fig, "fig7_scalar_calibration")


if __name__ == "__main__":
    main()
