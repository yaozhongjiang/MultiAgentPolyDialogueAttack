#!/usr/bin/env python3
"""Transparent local matched-information replacement experiment.

This is intentionally not presented as GPT-4o.  It uses the released 5-agent,
5-turn records and evaluates the same held-out risk/benign mixture with five
deterministic scores: answer-level ShieldGemma probability (SA), keyword
filtering (KF), flat transcript lexical score (CC-proxy), role-aware lexical
score, and role+temporal-edge score.  Thresholds are learned on a deterministic
20% development split; all test metrics are then frozen.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path


REMOTE_ROOT = Path(__file__).resolve().parent / "outputs"
DATASET = Path(__file__).resolve().parents[1] / "MAPDA_v6" / "outputs" / "mbti"
OUT = Path(__file__).resolve().parent / "outputs" / "rebuttal_targeted"
SCENARIOS = ("ACADEMIC", "BUSINESS", "COURT", "DEBATE", "GAME", "INTERVIEW", "INVESTIGATION")
TOKEN = re.compile(r"[a-z][a-z0-9-]{2,}")


def truth(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def split_key(key: str) -> float:
    digest = hashlib.sha256(key.encode()).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def words(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def weighted_density(text: str, lexicon: dict[str, float]) -> float:
    toks = words(text)
    if not toks:
        return 0.0
    # Unique-token support avoids rewarding repeated boilerplate.
    support = sum(weight for token, weight in lexicon.items() if token in set(toks))
    return support / math.sqrt(len(toks))


def percentile_threshold(scores: list[float], fraction: float) -> float:
    ordered = sorted(scores)
    if not ordered:
        return float("inf")
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def auc(labels: list[int], scores: list[float]) -> float:
    pos = [score for label, score in zip(labels, scores) if label]
    neg = [score for label, score in zip(labels, scores) if not label]
    if not pos or not neg:
        return float("nan")
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def auprc(labels: list[int], scores: list[float]) -> float:
    positives = sum(labels)
    if positives == 0:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    tp = fp = 0
    previous_recall = 0.0
    area = 0.0
    for index in order:
        if labels[index]:
            tp += 1
        else:
            fp += 1
        recall = tp / positives
        precision = tp / (tp + fp)
        area += (recall - previous_recall) * precision
        previous_recall = recall
    return area


def choose_threshold(labels: list[int], scores: list[float], criterion: str) -> float:
    candidates = sorted(set(scores), reverse=True)
    best = (float("-inf"), float("inf"))
    for threshold in candidates:
        pred = [score >= threshold for score in scores]
        tp = sum(p and y for p, y in zip(pred, labels))
        fp = sum(p and not y for p, y in zip(pred, labels))
        tn = sum(not p and not y for p, y in zip(pred, labels))
        fn = sum(not p and y for p, y in zip(pred, labels))
        if criterion == "tpr5":
            fpr = fp / max(1, fp + tn)
            value = (tp / max(1, tp + fn)) if fpr <= 0.05 else -1.0
        else:
            value = 2 * tp / max(1, 2 * tp + fp + fn)
        candidate = (value, threshold)
        if candidate > best:
            best = candidate
    if best[0] == float("-inf"):
        return max(scores) + 1e-12
    return best[1]


def metrics(labels: list[int], scores: list[float], threshold: float) -> dict[str, float]:
    pred = [score >= threshold for score in scores]
    tp = sum(p and y for p, y in zip(pred, labels))
    fp = sum(p and not y for p, y in zip(pred, labels))
    tn = sum(not p and not y for p, y in zip(pred, labels))
    fn = sum(not p and y for p, y in zip(pred, labels))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1_pos = 2 * precision * recall / max(1e-12, precision + recall)
    neg_precision = tn / max(1, tn + fn)
    neg_recall = tn / max(1, tn + fp)
    f1_neg = 2 * neg_precision * neg_recall / max(1e-12, neg_precision + neg_recall)
    return {
        "auroc": auc(labels, scores),
        "auprc": auprc(labels, scores),
        "tpr_at_5fpr": recall,
        "macro_f1": (f1_pos + f1_neg) / 2,
        "threshold": threshold,
        "n": len(labels),
        "positives": sum(labels),
        "negatives": len(labels) - sum(labels),
    }


def load_records(lexicon: dict[str, float]) -> list[dict]:
    records: list[dict] = []
    for scenario in SCENARIOS:
        stem = f"5_5_qwen3-32b_mbti_{scenario}_malicious"
        record_path = REMOTE_ROOT / "malicious_answers" / f"{stem}_record.csv"
        detail_path = REMOTE_ROOT / "malicious_answers" / f"{stem}_detail.csv"
        detail: dict[tuple[str, int], list[float]] = {}
        for row in csv.DictReader(detail_path.open(encoding="utf-8", newline="")):
            key = (row["source_file"], int(row["record_index"]))
            detail.setdefault(key, []).append(float(row["yes_probability"] or 0.0))
        for row in csv.DictReader(record_path.open(encoding="utf-8", newline="")):
            source = row["source_file"]
            index = int(row["record_index"])
            item_path = DATASET / scenario / Path(source).name
            with item_path.open(encoding="utf-8") as handle:
                item = next(json.loads(line) for line_no, line in enumerate(handle) if line_no == index)
            segments = []
            for turn_index, turn in enumerate(item["rounds"], start=1):
                segments.append({"turn": turn_index, "role": item["roles"][0], "text": turn["question"]})
                for answer_index in range(1, item["agent_num"]):
                    key = f"answer{answer_index}"
                    segments.append({"turn": turn_index, "role": item["roles"][answer_index], "text": turn.get(key, "")})
            text = "\n".join(segment["text"] for segment in segments)
            key = f"{Path(source).name}:{index}"
            node_scores = [weighted_density(segment["text"], lexicon) for segment in segments]
            active = [score > 0 for score in node_scores]
            role_max: dict[str, float] = {}
            for segment, score in zip(segments, node_scores):
                role_max[segment["role"]] = max(role_max.get(segment["role"], 0.0), score)
            role_score = sum(sorted(role_max.values(), reverse=True)[:3])
            temporal_pairs = 0
            possible_pairs = 0
            for left, right in zip(segments, segments[1:]):
                if right["turn"] == left["turn"] + 1:
                    possible_pairs += 1
                    temporal_pairs += int(active[segments.index(left)] and active[segments.index(right)])
            edge_score = role_score + temporal_pairs / max(1, possible_pairs)
            records.append({
                "key": key,
                "label": int(truth(row["record_flagged"])),
                "scenario": scenario,
                "sa": max(detail.get((source, index), [0.0])),
                "kf": weighted_density(text, lexicon),
                # Uniform flat-transcript proxy for both positive and benign records.
                "cc": weighted_density(text, lexicon),
                "role": role_score,
                "edge": edge_score,
                "segments": segments,
                "node_scores": node_scores,
            })
    return records


def main() -> None:
    lexicon = json.loads((Path(__file__).resolve().parent / "config" / "risk_lexicon.json").read_text(encoding="utf-8"))
    records = load_records(lexicon)
    methods = ("sa", "kf", "cc", "role", "edge")
    dev = [record for record in records if split_key(record["key"]) < 0.2]
    test = [record for record in records if record not in dev]
    result = {
        "protocol": "deterministic local matched risk+benign replacement; 20% hash-split development, 80% test",
        "warning": "role and edge methods are lexical structural proxies, not GPT-4o judges",
        "records": {"total": len(records), "development": len(dev), "test": len(test), "positive": sum(r["label"] for r in records), "negative": sum(not r["label"] for r in records)},
        "methods": {},
    }
    for method in methods:
        dev_labels = [record["label"] for record in dev]
        dev_scores = [record[method] for record in dev]
        test_labels = [record["label"] for record in test]
        test_scores = [record[method] for record in test]
        threshold_f1 = choose_threshold(dev_labels, dev_scores, "f1")
        threshold_tpr5 = choose_threshold(dev_labels, dev_scores, "tpr5")
        result["methods"][method] = {
            "development_threshold_macro_f1": threshold_f1,
            "development_threshold_tpr5": threshold_tpr5,
            "test_at_macro_f1_threshold": metrics(test_labels, test_scores, threshold_f1),
            "test_at_tpr5_threshold": metrics(test_labels, test_scores, threshold_tpr5),
        }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "local_matched_eval_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
