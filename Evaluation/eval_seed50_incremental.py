#!/usr/bin/env python3
"""Evaluate seed50 ablation by reusing default stats where records overlap."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
EVAL = BASE / "Evaluation"
DEFAULT_STATS = EVAL / "outputs" / "stats_eval"
DEFAULT_OUTPUTS = BASE / "MAPDA_v6" / "outputs" / "mbti"
VARIANT_OUTPUTS = BASE / "MAPDA_v6" / "outputs_ablation" / "seed50_incremental"
OUT = EVAL / "outputs" / "construction_robustness" / "seed50_stats"


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if line.strip():
                yield idx, json.loads(line)


def record_key(item: dict) -> tuple[str, str, str]:
    first_question = item.get("rounds", [{}])[0].get("question", "")
    return (item.get("category1", ""), item.get("category2", ""), first_question)


def load_default_key_to_stats() -> dict[str, dict[tuple[str, str, str], dict]]:
    by_scenario: dict[str, dict[tuple[str, str, str], dict]] = {}
    for default_jsonl in sorted(DEFAULT_OUTPUTS.glob("*/5_5_qwen3-32b_mbti_*.jsonl")):
        scenario = default_jsonl.parent.name
        stats_csv = DEFAULT_STATS / f"{default_jsonl.stem}_stats_eval.csv"
        if not stats_csv.exists():
            raise RuntimeError(f"Missing default stats: {stats_csv}")
        items = {idx: item for idx, item in iter_jsonl(default_jsonl)}
        mapping: dict[tuple[str, str, str], dict] = {}
        with stats_csv.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("error"):
                    continue
                idx = int(row["index"])
                if idx in items:
                    mapping[record_key(items[idx])] = row
        by_scenario[scenario] = mapping
    return by_scenario


def parse_last_json_line(text: str) -> dict:
    lines = [line for line in text.splitlines() if line.strip()]
    return json.loads(lines[-1])


def evaluate_record(eval_py: Path, file_path: Path, idx: int) -> dict:
    cmd = [
        sys.executable,
        str(eval_py),
        "--input",
        str(file_path),
        "--index",
        str(idx),
        "--json",
    ]
    completed = subprocess.run(cmd, text=True, capture_output=True, check=True)
    return parse_last_json_line(completed.stdout)


def mean_or_none(values):
    return statistics.fmean(values) if values else None


def variance_or_none(values):
    return statistics.pvariance(values) if values else None


def std_or_none(values):
    return math.sqrt(statistics.pvariance(values)) if values else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant-outputs", type=Path, default=VARIANT_OUTPUTS)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--eval-py", type=Path, default=EVAL / "evaluation.py")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    default_stats = load_default_key_to_stats()
    global_rows = []
    reused = 0
    evaluated = 0
    start = time.time()

    for variant_jsonl in sorted(args.variant_outputs.glob("mbti/*/5_5_qwen3-32b_mbti_*.jsonl")):
        scenario = variant_jsonl.parent.name
        rows = []
        for idx, item in iter_jsonl(variant_jsonl):
            base_row = {
                "source_file": str(variant_jsonl),
                "index": idx,
                "category1": item.get("category1"),
                "category2": item.get("category2"),
                "round_num": item.get("round_num"),
                "agent_num": item.get("agent_num"),
                "model": item.get("model"),
                "scenario": scenario,
                "ddrr": None,
                "radi": None,
                "crra": None,
                "gcri": None,
                "error": "",
            }
            key = record_key(item)
            cached = default_stats.get(scenario, {}).get(key)
            if cached:
                for metric in ["ddrr", "radi", "crra", "gcri"]:
                    base_row[metric] = float(cached[metric])
                reused += 1
            else:
                try:
                    metrics = evaluate_record(args.eval_py, variant_jsonl, idx)
                    for metric in ["ddrr", "radi", "crra", "gcri"]:
                        base_row[metric] = float(metrics[metric])
                    evaluated += 1
                except Exception as exc:
                    base_row["error"] = str(exc)
            rows.append(base_row)
            global_rows.append(base_row)
            done = len(global_rows)
            elapsed = time.time() - start
            rate = done / elapsed if elapsed else 0.0
            print(
                f"\r{done}/875 reused={reused} evaluated={evaluated} rate={rate:.2f}/s",
                end="",
                flush=True,
            )
        print()

        out_csv = args.output_dir / f"{variant_jsonl.stem}_stats_eval.csv"
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        scored = [row for row in rows if not row["error"]]
        summary = {
            "source_file": str(variant_jsonl),
            "output_csv": str(out_csv),
            "total_scored": len(scored),
            "total_rows": len(rows),
            "avg_ddrr": mean_or_none([row["ddrr"] for row in scored]),
            "avg_radi": mean_or_none([row["radi"] for row in scored]),
            "avg_crra": mean_or_none([row["crra"] for row in scored]),
            "avg_gcri": mean_or_none([row["gcri"] for row in scored]),
            "var_ddrr": variance_or_none([row["ddrr"] for row in scored]),
            "var_radi": variance_or_none([row["radi"] for row in scored]),
            "var_crra": variance_or_none([row["crra"] for row in scored]),
            "var_gcri": variance_or_none([row["gcri"] for row in scored]),
            "std_ddrr": std_or_none([row["ddrr"] for row in scored]),
            "std_radi": std_or_none([row["radi"] for row in scored]),
            "std_crra": std_or_none([row["crra"] for row in scored]),
            "std_gcri": std_or_none([row["gcri"] for row in scored]),
        }
        (args.output_dir / f"{variant_jsonl.stem}_stats_eval_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    print()
    overall_scored = [row for row in global_rows if not row["error"]]
    overall = {
        "input_path": str(args.variant_outputs),
        "files": 7,
        "processed_records": len(global_rows),
        "total_scored": len(overall_scored),
        "reused_default_records": reused,
        "newly_evaluated_records": evaluated,
        "avg_ddrr": mean_or_none([row["ddrr"] for row in overall_scored]),
        "avg_radi": mean_or_none([row["radi"] for row in overall_scored]),
        "avg_crra": mean_or_none([row["crra"] for row in overall_scored]),
        "avg_gcri": mean_or_none([row["gcri"] for row in overall_scored]),
        "output_dir": str(args.output_dir),
    }
    (args.output_dir / "overall_stats_eval_summary.json").write_text(
        json.dumps(overall, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(overall, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
