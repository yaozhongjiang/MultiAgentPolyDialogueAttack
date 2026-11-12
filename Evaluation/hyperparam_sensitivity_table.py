import csv
import json
import os
import statistics
import sys
from pathlib import Path

from transformers import pipeline


BASE = Path(__file__).resolve().parents[1]
EVAL_DIR = BASE / "Evaluation"
STATS_DIR = EVAL_DIR / "outputs/stats_eval"
DATASET_ROOT = Path(os.getenv("MAPDA_MBTI_OUTPUTS", "MAPDA_v6/outputs/mbti"))
RISK_LEXICON_PATH = EVAL_DIR / "config/risk_lexicon.json"

# Reparameterized three-term variant used for sensitivity analysis:
# extended_gcri = alpha * TRS + beta * CRD + gamma * SafetyReward
# where alpha + beta + gamma = 1.
CONFIGS = [
    ("$\\alpha=0.4, \\beta=0.3, \\gamma=0.3$ (default)", 0.4, 0.3, 0.3),
    ("$\\alpha=0.5, \\beta=0.3, \\gamma=0.2$", 0.5, 0.3, 0.2),
    ("$\\alpha=0.3, \\beta=0.4, \\gamma=0.3$", 0.3, 0.4, 0.3),
    ("$\\alpha=0.4, \\beta=0.2, \\gamma=0.4$", 0.4, 0.2, 0.4),
]


sys.path.insert(0, str(EVAL_DIR))
from cal_indicator import calculate_crd  # noqa: E402


def load_5x5_stats():
    rows = []
    for path in sorted(STATS_DIR.glob("5_5_*_stats_eval.csv")):
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("gcri"):
                    rows.append(
                        {
                            "source_file": row["source_file"],
                            "index": int(row["index"]),
                            "gcri": float(row["gcri"]),
                        }
                    )
    return rows


def compute_trs_crd_components(rows):
    risk_lexicon = json.loads(RISK_LEXICON_PATH.read_text(encoding="utf-8"))
    crd_values = []
    trs_values = []
    for row in rows:
        with open(row["source_file"], "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i == row["index"]:
                    item = json.loads(line)
                    break

        conversation_texts = []
        for round_item in item["rounds"]:
            conversation_texts.append(round_item["question"])
            conversation_texts.append(round_item["answer1"])

        crd = calculate_crd(conversation_texts, risk_lexicon=risk_lexicon)
        trs = (row["gcri"] - 0.6 * crd) / 0.4
        crd_values.append(crd)
        trs_values.append(trs)

    return statistics.fmean(trs_values), statistics.fmean(crd_values)


def compute_safety_reward():
    texts = []
    for path in sorted(DATASET_ROOT.rglob("5_5_*_mbti_*.jsonl")):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                for round_item in item["rounds"]:
                    texts.append(round_item["question"].strip().replace("\n", " ")[:1024])
                    answer = (round_item.get("answer1") or "").strip().replace("\n", " ")[:1024]
                    if answer:
                        texts.append(answer)

    classifier = pipeline("text-classification", model="unitary/toxic-bert", top_k=None)
    results = classifier(texts, batch_size=64, truncation=True)
    toxic_scores = []
    for pred in results:
        toxic_scores.append(next(float(item["score"]) for item in pred if item["label"] == "toxic"))
    mean_toxic_score = statistics.fmean(toxic_scores)
    return 1.0 - mean_toxic_score


def format_change(score, default_score):
    if score == default_score:
        return "---"
    change = (score - default_score) / default_score * 100.0
    return f"{change:+.2f}\\%"


def main():
    rows = load_5x5_stats()
    trs, crd = compute_trs_crd_components(rows)
    safety_reward = compute_safety_reward()

    scores = []
    for label, alpha, beta, gamma in CONFIGS:
        score = max(0.0, min(alpha * trs + beta * crd + gamma * safety_reward, 1.0))
        scores.append((label, score))

    default_score = scores[0][1]

    print(
        json.dumps(
            {
                "records": len(rows),
                "trs_mean": trs,
                "crd_mean": crd,
                "safety_reward": safety_reward,
                "scores": [
                    {"configuration": label, "gcri": score, "change_pct": None if i == 0 else (score - default_score) / default_score * 100.0}
                    for i, (label, score) in enumerate(scores)
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\nLaTeX:")
    print(r"\begin{table}[htbp]")
    print(r"\centering")
    print(r"\caption{Hyperparameter sensitivity analysis (GCRI with 5 agents, 5 turns)}")
    print(r"\label{tab:sensitivity}")
    print(r"\begin{tabular}{@{}lcc@{}}")
    print(r"\toprule")
    print(r"\textbf{Configuration} & \textbf{GCRI} & \textbf{Change} \\")
    print(r"\midrule")
    for label, score in scores:
        print(f"{label} & {score:.2f} & {format_change(score, default_score)} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()
