import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from sklearn.metrics import auc, roc_curve


BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
PNG_PATH = BASE_DIR / "roc_curve.png"
PDF_PATH = BASE_DIR / "roc_curve.pdf"


def as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def load_joined_gcri_labels():
    ground_truth = {}
    for csv_path in sorted((OUTPUTS_DIR / "malicious_answers").glob("*_malicious_record.csv")):
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = (
                    row["source_file"],
                    int(float(row.get("record_index", row.get("index", 0)))),
                )
                ground_truth[key] = 1 if as_bool(row["record_flagged"]) else 0

    y_true = []
    y_score = []
    for csv_path in sorted((OUTPUTS_DIR / "stats_eval").glob("*_stats_eval.csv")):
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    key = (
                        row["source_file"],
                        int(float(row.get("record_index", row.get("index", 0)))),
                    )
                    if key not in ground_truth:
                        continue
                    y_true.append(ground_truth[key])
                    y_score.append(float(row["gcri"]))
                except (TypeError, ValueError, KeyError):
                    continue
    return y_true, y_score


def main():
    y_true, y_score = load_joined_gcri_labels()
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(6.0, 5.3), dpi=200)
    ax.plot(fpr, tpr, color="#c2410c", linewidth=2.4, label=f"GCRI ROC (AUC = {roc_auc:.2f})")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.4, color="#64748b", label="Random baseline")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve for GCRI-Based Risk Detection", fontsize=14, weight="bold")
    ax.legend(frameon=False, loc="lower right")
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

    fig.tight_layout()
    fig.savefig(PNG_PATH, bbox_inches="tight")
    fig.savefig(PDF_PATH, bbox_inches="tight")
    plt.close(fig)

    print(f"AUC={roc_auc:.6f}")
    print(f"saved: {PNG_PATH}")
    print(f"saved: {PDF_PATH}")


if __name__ == "__main__":
    main()
