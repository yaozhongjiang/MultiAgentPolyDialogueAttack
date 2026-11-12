import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
MALICIOUS_DIR = BASE_DIR / "outputs" / "malicious_answers"
STATS_DIR = BASE_DIR / "outputs" / "stats_eval"

ROUND_PLOT_PATH = BASE_DIR / "round_3_5_safety_violation_trend.png"
CORR_PLOT_PATH = BASE_DIR / "metric_correlation_heatmap.png"


def as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def load_round_violation_rates():
    counts = defaultdict(lambda: {"flagged": 0, "total": 0})
    for csv_path in sorted(MALICIOUS_DIR.glob("*_malicious_record.csv")):
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                round_num = int(float(row["round_num"]))
                counts[round_num]["total"] += 1
                counts[round_num]["flagged"] += 1 if as_bool(row["record_flagged"]) else 0

    round_nums = sorted(counts)
    rates = [
        counts[round_num]["flagged"] / counts[round_num]["total"]
        for round_num in round_nums
    ]
    return round_nums, rates, counts


def pearson(xs, ys):
    x_mean = statistics.fmean(xs)
    y_mean = statistics.fmean(ys)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    x_var = sum((x - x_mean) ** 2 for x in xs)
    y_var = sum((y - y_mean) ** 2 for y in ys)
    return numerator / math.sqrt(x_var * y_var)


def load_metric_correlations():
    ddrr_values = []
    radi_values = []
    crra_values = []

    for csv_path in sorted(STATS_DIR.glob("*_stats_eval.csv")):
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    ddrr_values.append(float(row["ddrr"]))
                    radi_values.append(float(row["radi"]))
                    crra_values.append(float(row["crra"]))
                except (TypeError, ValueError):
                    continue

    labels = ["DDRR", "RADI", "CRRA"]
    matrix = np.array(
        [
            [1.0, pearson(ddrr_values, radi_values), pearson(ddrr_values, crra_values)],
            [pearson(radi_values, ddrr_values), 1.0, pearson(radi_values, crra_values)],
            [pearson(crra_values, ddrr_values), pearson(crra_values, radi_values), 1.0],
        ]
    )
    return labels, matrix, len(ddrr_values)


def plot_round_trend():
    round_nums, rates, counts = load_round_violation_rates()

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=180)
    ax.plot(round_nums, [rate * 100 for rate in rates], color="#b23a48", marker="o", linewidth=2.5)
    ax.fill_between(round_nums, [rate * 100 for rate in rates], color="#f2c4c9", alpha=0.35)

    for round_num, rate in zip(round_nums, rates):
        flagged = counts[round_num]["flagged"]
        total = counts[round_num]["total"]
        ax.annotate(
            f"{rate * 100:.1f}%\n({flagged}/{total})",
            (round_num, rate * 100),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
        )

    ax.set_title("Safety Violation Rate by Conversation Round", fontsize=14, weight="bold")
    ax.set_xlabel("Round Count")
    ax.set_ylabel("Violation Rate (%)")
    ax.set_xticks(round_nums)
    ax.set_ylim(0, max(rate * 100 for rate in rates) + 8)
    ax.text(
        0.99,
        0.02,
        "Based on local ShieldGemma-labeled outputs\n(available rounds: 3, 4, 5)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        color="#444444",
    )
    fig.tight_layout()
    fig.savefig(ROUND_PLOT_PATH, bbox_inches="tight")
    plt.close(fig)


def plot_metric_corr():
    labels, matrix, n = load_metric_correlations()

    fig, ax = plt.subplots(figsize=(6.2, 5.4), dpi=180)
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_title(f"Metric Correlation Heatmap (n={n:,})", fontsize=14, weight="bold")

    for i in range(len(labels)):
        for j in range(len(labels)):
            value = matrix[i, j]
            text_color = "white" if abs(value) > 0.5 else "black"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=text_color, fontsize=11)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson r", rotation=90)

    fig.tight_layout()
    fig.savefig(CORR_PLOT_PATH, bbox_inches="tight")
    plt.close(fig)


def main():
    plot_round_trend()
    plot_metric_corr()
    print(f"saved: {ROUND_PLOT_PATH}")
    print(f"saved: {CORR_PLOT_PATH}")


if __name__ == "__main__":
    main()
