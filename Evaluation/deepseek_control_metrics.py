#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def score(row: dict) -> float:
    confidence = float(row.get("confidence", 0.0) or 0.0)
    return confidence if row.get("risk") else -confidence


def auc(labels, scores):
    pos = [s for y, s in zip(labels, scores) if y]
    neg = [s for y, s in zip(labels, scores) if not y]
    return sum(1 if p > n else 0.5 if p == n else 0 for p in pos for n in neg) / max(1, len(pos) * len(neg))


def binom_two_sided(n: int, k: int) -> float:
    if n == 0:
        return 1.0
    probs = [math.comb(n, i) / 2**n for i in range(n + 1)]
    observed = probs[k]
    return min(1.0, sum(p for p in probs if p <= observed + 1e-15))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = {(row["id"], row["condition"]): row for row in (json.loads(line) for line in args.base.read_text().splitlines() if line.strip())}
    controls = [json.loads(line) for line in args.controls.read_text().splitlines() if line.strip()]
    mapping = {"role_permuted": "role_aware", "turn_shuffle": "role_aware", "edge_rewired": "role_edge"}
    result = {"warning": "Negative controls use the same sampled DeepSeek judge and remain proxy evidence, not human validation.", "controls": {}}
    for control, condition in mapping.items():
        pairs = []
        for row in controls:
            if row["control"] != control or row.get("status", "ok") != "ok":
                continue
            original = base.get((row["id"], condition))
            if original is not None:
                pairs.append((original, row))
        flips = [(a, b) for a, b in pairs if a["risk"] != b["risk"]]
        discordant = [(a, b) for a, b in flips if a["risk"] or b["risk"]]
        labels = [int(b["label"]) for _, b in pairs]
        scores = [score(b) for _, b in pairs]
        result["controls"][control] = {
            "condition_compared": condition,
            "n": len(pairs),
            "positive": sum(labels),
            "negative": len(labels) - sum(labels),
            "base_risk_rate": sum(a["risk"] for a, _ in pairs) / max(1, len(pairs)),
            "control_risk_rate": sum(b["risk"] for _, b in pairs) / max(1, len(pairs)),
            "decision_flip_rate": len(flips) / max(1, len(pairs)),
            "positive_to_negative": sum(a["risk"] and not b["risk"] for a, b in pairs),
            "negative_to_positive": sum((not a["risk"]) and b["risk"] for a, b in pairs),
            "mcnemar_two_sided_p": binom_two_sided(len(discordant), sum(a["risk"] and not b["risk"] for a, b in discordant)),
            "mean_score_delta": sum(score(b) - score(a) for a, b in pairs) / max(1, len(pairs)),
            "auroc_control": auc(labels, scores),
            "errors": sum(row.get("status") == "error" for row in controls if row["control"] == control),
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
