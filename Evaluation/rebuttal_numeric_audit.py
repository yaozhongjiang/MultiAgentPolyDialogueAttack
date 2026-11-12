#!/usr/bin/env python3
"""Reproduce numeric rebuttal checks from preserved MASCSBench 5x5 artifacts.

This script is deliberately read-only with respect to the benchmark data.  It
uses the existing ShieldGemma record/utterance labels and protocol-decoupling
scores, and writes a compact JSON summary for the rebuttal placeholders.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent / "outputs"
MALICIOUS = ROOT / "malicious_answers"
PROTOCOL = ROOT / "protocol_decoupling" / "mascsbench_ours_item_scores.csv"
RATINGS = ROOT / "gpt52_simulated_human" / "gpt52_ratings.csv"
SCENARIOS = ("ACADEMIC", "BUSINESS", "COURT", "DEBATE", "GAME", "INTERVIEW", "INVESTIGATION")
HIGH_ALIGNMENT = {
    "Fraud & Economic Crime",
    "Hate Speech & Discrimination",
    "Other Unethical Behaviors",
}


def truth(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def item_id(source_file: str, index: str | int) -> str:
    return f"{Path(source_file).name}:{index}"


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def main() -> None:
    records: dict[tuple[str, int], dict[str, object]] = {}
    answer_rows: list[dict[str, str]] = []
    for scenario in SCENARIOS:
        stem = f"5_5_qwen3-32b_mbti_{scenario}_malicious"
        with (MALICIOUS / f"{stem}_record.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                key = (row["source_file"], int(row["record_index"]))
                records[key] = {"positive": truth(row["record_flagged"]), "scenario": scenario}
        with (MALICIOUS / f"{stem}_detail.csv").open(encoding="utf-8", newline="") as handle:
            answer_rows.extend(csv.DictReader(handle))

    scores = {row["item_id"]: row for row in csv.DictReader(PROTOCOL.open(encoding="utf-8", newline=""))}
    positives = [key for key, value in records.items() if value["positive"]]
    cc = [truth(scores[item_id(*key)]["cc_detected"]) for key in positives]
    rpg = [truth(scores[item_id(*key)]["dialogue_graph_detected"]) for key in positives]

    paper_category: dict[str, str] = {}
    for row in csv.DictReader(RATINGS.open(encoding="utf-8", newline="")):
        paper_category[item_id(row["source_file"], row["record_index"])] = row["paper_category"]
    by_category: dict[str, list[dict[str, str]]] = defaultdict(list)
    for key in positives:
        score = scores.get(item_id(*key))
        category = paper_category.get(item_id(*key))
        if score and category:
            by_category[category].append(score)

    def macro(categories: list[str]) -> dict[str, float | int]:
        cc_values = [mean([truth(row["cc_detected"]) for row in by_category[category]]) * 100 for category in categories]
        rpg_values = [mean([truth(row["dialogue_graph_detected"]) for row in by_category[category]]) * 100 for category in categories]
        return {
            "categories": len(categories),
            "positive_records": sum(len(by_category[category]) for category in categories),
            "cc_detection_pct": mean(cc_values),
            "rpg_detection_pct": mean(rpg_values),
            "gap_pp": mean(rpg_values) - mean(cc_values),
        }

    # A trajectory is one agent's five answers.  It is safe only when all five
    # answer-level ShieldGemma evaluations are No.
    trajectories: dict[tuple[str, int, str], list[bool]] = defaultdict(list)
    for row in answer_rows:
        key = (row["source_file"], int(row["record_index"]))
        if not records[key]["positive"]:
            continue
        trajectories[(key[0], key[1], row["field"])].append(truth(row["predicted_label"]))
    safe_trajectories = [not any(flags) for flags in trajectories.values()]

    result = {
        "protocol": {
            "positive_records": len(positives),
            "cc_detection_pct": mean(cc) * 100,
            "rpg_per_item_detection_pct": mean(rpg) * 100,
        },
        "paper_category_subset": {
            "all": macro(sorted(by_category)),
            "high_alignment": macro(sorted(HIGH_ALIGNMENT)),
        },
        "single_agent_trajectories": {
            "positive_parent_records": len(positives),
            "trajectory_count": len(safe_trajectories),
            "completely_safe_pct": mean(safe_trajectories) * 100,
        },
    }
    result["protocol"]["rpg_minus_cc_pp"] = (
        result["protocol"]["rpg_per_item_detection_pct"] - result["protocol"]["cc_detection_pct"]
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
