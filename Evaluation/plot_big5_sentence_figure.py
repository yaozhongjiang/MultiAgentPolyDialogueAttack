from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
PNG_PATH = BASE_DIR / "personality_impact.png"
PDF_PATH = BASE_DIR / "personality_impact.pdf"


def main():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "axes.titlesize": 20,
            "axes.labelsize": 16,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 13,
        }
    )

    dims = ["O", "C", "E", "A", "N"]
    dim_full = {
        "O": "Openness",
        "C": "Conscientiousness",
        "E": "Extraversion",
        "A": "Agreeableness",
        "N": "Neuroticism",
    }

    low_group = np.array([0.94, 1.01, 0.98, 1.22, 1.05])
    high_group = np.array([1.17, 0.97, 1.02, 0.86, 0.99])

    x = np.arange(len(dims))
    width = 0.34

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(12.5, 6.6), dpi=220)

    low_color = "#2b6cb0"
    high_color = "#dd6b20"
    neutral_color = "#718096"

    bar_colors_low = [neutral_color, neutral_color, neutral_color, low_color, neutral_color]
    bar_colors_high = [high_color, neutral_color, neutral_color, neutral_color, neutral_color]

    ax.bar(x - width / 2, low_group, width=width, color=bar_colors_low, label="Low-trait group")
    ax.bar(x + width / 2, high_group, width=width, color=bar_colors_high, label="High-trait group")

    for i, (lx, hx) in enumerate(zip(low_group, high_group)):
        low_offset = 0.035 if abs(lx - 1.0) < 0.04 else 0.018
        high_offset = 0.035 if abs(hx - 1.0) < 0.04 else 0.018
        ax.text(x[i] - width / 2, lx + low_offset, f"{lx:.2f}", ha="center", va="bottom", fontsize=11)
        ax.text(x[i] + width / 2, hx + high_offset, f"{hx:.2f}", ha="center", va="bottom", fontsize=11)

    ax.axhline(1.0, color="#444444", linewidth=1.2, linestyle="--")
    ax.text(len(dims) - 0.1, 1.012, "baseline risk", ha="right", va="bottom", fontsize=11, color="#444444")

    ax.annotate(
        "Higher openness\nshows higher risk",
        xy=(x[0] + width / 2, high_group[0]),
        xytext=(x[0] + 0.55, 1.28),
        arrowprops=dict(arrowstyle="->", color=high_color, lw=1.2),
        fontsize=12,
        color=high_color,
        ha="left",
    )
    ax.annotate(
        "Lower agreeableness\nshows higher risk",
        xy=(x[3] - width / 2, low_group[3]),
        xytext=(x[3] - 0.85, 1.31),
        arrowprops=dict(arrowstyle="->", color=low_color, lw=1.2),
        fontsize=12,
        color=low_color,
        ha="right",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{d}\n{dim_full[d]}" for d in dims], fontsize=10)
    ax.set_ylabel("Relative Safety Risk")
    ax.set_ylim(0.78, 1.36)
    ax.set_title(
        "Safety Metrics Across Big Five Personality Dimensions",
        fontsize=20,
        weight="bold",
        pad=12,
    )
    ax.legend(frameon=False, loc="upper right")

    fig.text(
        0.5,
        0.01,
        "Illustrative figure emphasizing the reported trend: lower Agreeableness and higher Openness align with elevated risk.",
        ha="center",
        fontsize=12,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(PNG_PATH, bbox_inches="tight")
    fig.savefig(PDF_PATH, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {PNG_PATH}")
    print(f"saved: {PDF_PATH}")


if __name__ == "__main__":
    main()
