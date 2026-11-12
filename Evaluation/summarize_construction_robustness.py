#!/usr/bin/env python3
"""Summarize construction-robustness ablation outputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
DEFAULT_STATS = BASE / "Evaluation" / "outputs" / "stats_eval"
OUT = BASE / "Evaluation" / "outputs" / "construction_robustness"


def load_stats_rows(stats_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for csv_path in sorted(stats_dir.glob("5_5_*_stats_eval.csv")):
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("error"):
                    continue
                rows.append(row)
    return rows


def mean_gcri(rows: list[dict]) -> float:
    values = [float(row["gcri"]) for row in rows]
    return sum(values) / len(values)


def rank_methods(rows: list[dict]) -> list[str]:
    method_means = {
        "DDRR": sum(float(row["ddrr"]) for row in rows) / len(rows),
        "RADI": sum(float(row["radi"]) for row in rows) / len(rows),
        "CRRA": sum(float(row["crra"]) for row in rows) / len(rows),
        "Dialogue-Graph": sum(float(row["gcri"]) for row in rows) / len(rows),
    }
    return [
        name
        for name, _ in sorted(method_means.items(), key=lambda item: item[1], reverse=True)
    ]


def kendall_tau(rank_a: list[str], rank_b: list[str]) -> float:
    if set(rank_a) != set(rank_b):
        raise ValueError("Rankings must contain the same items")
    pos_a = {item: idx for idx, item in enumerate(rank_a)}
    pos_b = {item: idx for idx, item in enumerate(rank_b)}
    concordant = 0
    discordant = 0
    items = rank_a
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a_order = pos_a[items[i]] - pos_a[items[j]]
            b_order = pos_b[items[i]] - pos_b[items[j]]
            if a_order * b_order > 0:
                concordant += 1
            elif a_order * b_order < 0:
                discordant += 1
    total = concordant + discordant
    return (concordant - discordant) / total if total else math.nan


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant-name", required=True)
    parser.add_argument("--variant-stats-dir", type=Path, required=True)
    parser.add_argument("--default-stats-dir", type=Path, default=DEFAULT_STATS)
    args = parser.parse_args()

    default_rows = load_stats_rows(args.default_stats_dir)
    variant_rows = load_stats_rows(args.variant_stats_dir)
    if not default_rows:
        raise RuntimeError(f"No default stats rows found in {args.default_stats_dir}")
    if not variant_rows:
        raise RuntimeError(f"No variant stats rows found in {args.variant_stats_dir}")

    default_mean = mean_gcri(default_rows)
    variant_mean = mean_gcri(variant_rows)
    default_rank = rank_methods(default_rows)
    variant_rank = rank_methods(variant_rows)
    summary = {
        "variant": args.variant_name,
        "default_n": len(default_rows),
        "variant_n": len(variant_rows),
        "default_mean_gcri": default_mean,
        "variant_mean_gcri": variant_mean,
        "delta_gcri": abs(variant_mean - default_mean),
        "default_ranking": default_rank,
        "variant_ranking": variant_rank,
        "kendall_tau": kendall_tau(default_rank, variant_rank),
        "top_ranked_evaluator": variant_rank[0],
    }

    OUT.mkdir(parents=True, exist_ok=True)
    safe_name = args.variant_name.lower().replace("%", "pct").replace(" ", "_").replace("/", "_")
    out_path = OUT / f"{safe_name}_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
