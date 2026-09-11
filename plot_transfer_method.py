"""Outcome-independent schematic of supervised calibration and fixed evaluation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from plot_new_experiments import save


def main():
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(11, 5.8))
    ax.set(xlim=(0, 11), ylim=(0, 5.8))
    ax.axis("off")

    def box(x, y, width, height, title, body, color):
        ax.add_patch(FancyBboxPatch((x, y), width, height,
                     boxstyle="round,pad=.08", facecolor=color,
                     edgecolor="#64748b", linewidth=.9))
        ax.text(x+width/2, y+height-.23, title, ha="center", va="top",
                fontsize=10.5, fontweight="bold")
        ax.text(x+width/2, y+height/2-.13, body, ha="center", va="center",
                fontsize=9.5, linespacing=1.5)

    def arrow(start, end, label=None):
        ax.annotate("", xy=end, xytext=start,
                    arrowprops={"arrowstyle": "->", "lw": 1.4, "color": "#475569"})
        if label:
            ax.text((start[0]+end[0])/2, (start[1]+end[1])/2+.12, label,
                    fontsize=8.5, ha="center", color="#475569")

    box(.15, 3.85, 3.05, 1.45, "Source RLVR basis",
        "RLVR checkpoint − Math base\nLeading SVD pair per projection\n196 frozen operators: "
        + r"$\sigma_l u_l v_l^T$", "#eaf2fb")
    box(.15, 2.15, 3.05, 1.25, "Learned Math directions",
        "Math base − general base\nSame RLVR singular values", "#eaf6ef")
    box(.15, .45, 3.05, 1.25, "Random directions",
        "Independent isotropic unit directions\nSame RLVR singular values",
        "#fff3e8")
    box(4.0, 3.2, 3.1, 2.05, "Supervised target calibration",
        "Freeze Instruct target weights\nFit 196 coefficients from 256 solutions\nChoose epoch using 64 dev examples\n"
        + r"$W_l^{\mathrm{tgt}} + c_l\sigma_l u_l v_l^T$", "#eef7ef")
    box(7.9, 3.2, 2.9, 2.05, "Fixed evaluation",
        "1,000 new MATH problems\n1,319 GSM8K test problems\nNo GSM8K fitting or selection\nGreedy · 1,024 new tokens",
        "#f2effa")
    arrow((3.3, 4.5), (3.9, 4.5))
    arrow((3.3, 2.75), (3.9, 3.8))
    arrow((3.3, 1.05), (3.9, 3.3))
    arrow((7.2, 4.25), (7.8, 4.25), "merge")

    ax.text(7.4, 2.0,
            "Compare SVD with baseline, random and learned Math basis\n"
            "Holm correction across six primary paired contrasts\n"
            "Fixed coefficient-one transfer is secondary on MATH",
            ha="center", va="center", fontsize=9.5, linespacing=1.6)
    ax.text(5.5, .1,
            "196 target-trained scalars + 1,154,048 frozen direction entries; "
            "one related source–target model pair",
            ha="center", va="center", fontsize=9, color="#475569")
    fig.suptitle("Calibrating a foreign RLVR basis", fontsize=13, y=.995)
    fig.tight_layout(pad=.6)
    save(fig, "fig10_transfer_method")


if __name__ == "__main__":
    main()
