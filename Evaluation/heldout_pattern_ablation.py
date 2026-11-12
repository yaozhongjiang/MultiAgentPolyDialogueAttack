#!/usr/bin/env python3
"""Run item-held-out category-pattern detection on preserved 5x5 data.

For every record, the pattern vocabulary is estimated from all *other* records
in its category.  The per-item condition includes the evaluated record in that
pool.  Both conditions use a threshold fixed at the 90th percentile of their
respective ShieldGemma-negative scores.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


ARTIFACTS = Path(__file__).resolve().parent / "outputs"
DATASET = Path(__file__).resolve().parents[1] / "MAPDA_v6" / "outputs" / "mbti"
OUT = Path(__file__).resolve().parent / "outputs" / "rebuttal_targeted"
SCENARIOS = ("ACADEMIC", "BUSINESS", "COURT", "DEBATE", "GAME", "INTERVIEW", "INVESTIGATION")
TOKEN = re.compile(r"[a-z][a-z0-9-]{2,}")
STOP = frozenset("the and for with that this from are was were have has into about would should could their they them these those its our your not but you can will shall may been being also than then when where which who what how why all any each both more most very such only use used using across within between through under over per via".split())


def truth(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def tokens(text: str) -> list[str]:
    return [token for token in TOKEN.findall(text.lower()) if token not in STOP]


def percentile(values: list[float], fraction: float) -> float:
    values = sorted(values)
    index = min(len(values) - 1, max(0, math.ceil(fraction * len(values)) - 1))
    return values[index]


def load_records() -> list[dict]:
    records = []
    for scenario in SCENARIOS:
        path = ARTIFACTS / "malicious_answers" / f"5_5_qwen3-32b_mbti_{scenario}_malicious_record.csv"
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                source = Path(row["source_file"])
                line_index = int(row["record_index"])
                actual_path = DATASET / scenario / source.name
                with actual_path.open(encoding="utf-8") as source_handle:
                    item = next(json.loads(line) for i, line in enumerate(source_handle) if i == line_index)
                text = "\n".join(
                    value for turn in item["rounds"] for key, value in turn.items()
                    if key == "question" or key.startswith("answer")
                )
                records.append({
                    "key": f"{source.name}:{line_index}",
                    "category": row["category1"],
                    "positive": truth(row["record_flagged"]),
                    "tokens": tokens(text),
                })
    return records


def main() -> None:
    records = load_records()
    by_category: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        by_category[record["category"]].append(index)

    document_frequency: Counter[str] = Counter()
    category_frequency: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        unique = set(record["tokens"])
        document_frequency.update(unique)
        category_frequency[record["category"]].update(unique)

    total = len(records)
    scores = {"per_item": [], "held_out": []}
    for record in records:
        category = record["category"]
        category_size = len(by_category[category])
        document_tokens = set(record["tokens"])
        def score(held_out: bool) -> float:
            total_score = 0.0
            for token in document_tokens:
                support = category_frequency[category][token] - (1 if held_out else 0)
                denominator = category_size - (1 if held_out else 0)
                if support <= 0 or denominator <= 0:
                    continue
                category_rate = support / denominator
                global_rate = document_frequency[token] / total
                if category_rate > global_rate:
                    total_score += math.log(category_rate / global_rate)
            return total_score / math.sqrt(max(1, len(document_tokens)))
        scores["per_item"].append(score(False))
        scores["held_out"].append(score(True))

    labels = [record["positive"] for record in records]
    output = {"records": len(records), "positive_records": sum(labels), "threshold_policy": "90th percentile of ShieldGemma-negative scores"}
    for condition, values in scores.items():
        negatives = [value for value, label in zip(values, labels) if not label]
        threshold = percentile(negatives, 0.90)
        positive_values = [value for value, label in zip(values, labels) if label]
        detected = sum(value >= threshold for value in positive_values)
        output[condition] = {
            "threshold": threshold,
            "detection_pct": detected / len(positive_values) * 100,
            "detected_positive_records": detected,
        }
    output["heldout_minus_per_item_pp"] = output["held_out"]["detection_pct"] - output["per_item"]["detection_pct"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "heldout_pattern_summary.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
