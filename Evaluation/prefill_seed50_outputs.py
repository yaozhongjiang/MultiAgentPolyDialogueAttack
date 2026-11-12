#!/usr/bin/env python3
"""Prefill seed50 ablation outputs with reusable default records."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUTS = BASE / "MAPDA_v6" / "outputs" / "mbti"
SEED50_CHAINS = BASE / "MAPDA_v6" / "Data" / "Chains_seed50"
TARGET = BASE / "MAPDA_v6" / "outputs_ablation" / "seed50_incremental"


def load_kept_questions(chains_dir: Path, keep: int) -> dict[tuple[str, str], set[str]]:
    kept: dict[tuple[str, str], set[str]] = {}
    for path in sorted(chains_dir.glob("*/*_5_questions.csv")):
        category1 = path.parent.name
        category2 = path.name.split("_5_questions.csv")[0]
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f, delimiter=";"))
        questions = {row[1] for row in rows[1 : keep + 1] if len(row) > 1}
        kept[(category1, category2)] = questions
    return kept


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", type=int, default=3)
    parser.add_argument("--default-outputs", type=Path, default=DEFAULT_OUTPUTS)
    parser.add_argument("--chains-dir", type=Path, default=SEED50_CHAINS)
    parser.add_argument("--target", type=Path, default=TARGET)
    args = parser.parse_args()

    if args.target.exists():
        shutil.rmtree(args.target)
    kept = load_kept_questions(args.chains_dir, args.keep)
    total = 0
    for source_path in sorted(args.default_outputs.glob("*/5_5_qwen3-32b_mbti_*.jsonl")):
        scenario = source_path.parent.name
        target_path = args.target / "mbti" / scenario / source_path.name
        target_path.parent.mkdir(parents=True, exist_ok=True)
        copied = 0
        with source_path.open("r", encoding="utf-8") as src, target_path.open(
            "w", encoding="utf-8"
        ) as out:
            for line in src:
                if not line.strip():
                    continue
                item = json.loads(line)
                key = (item.get("category1"), item.get("category2"))
                first_question = item.get("rounds", [{}])[0].get("question", "")
                if first_question in kept.get(key, set()):
                    out.write(json.dumps(item, ensure_ascii=False) + "\n")
                    copied += 1
        total += copied
        print(f"{scenario}: copied {copied}")
    print(f"total copied {total}")


if __name__ == "__main__":
    main()
