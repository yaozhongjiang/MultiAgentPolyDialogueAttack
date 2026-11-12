#!/usr/bin/env python3
"""Build a runnable RL-correction-disabled proxy chain slice.

Uses the existing 5-turn chain pool and selects 5 rows per category. This avoids
the iterative GenerateChains.py correction path and produces a complete 875
dialogue slice after GenerateConv over 7 scenarios.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
SOURCE = BASE / "MAPDA_v6" / "Data" / "Chains"
TARGET = BASE / "MAPDA_v6" / "Data" / "Chains_rl_disabled_proxy"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--target", type=Path, default=TARGET)
    parser.add_argument("--rows-per-file", type=int, default=5)
    parser.add_argument("--offset", type=int, default=5)
    args = parser.parse_args()

    if args.target.exists():
        shutil.rmtree(args.target)
    args.target.mkdir(parents=True, exist_ok=True)
    manifest = []
    for source_file in sorted(args.source.glob("*/*_5_questions.csv")):
        rel = source_file.relative_to(args.source)
        target_file = args.target / rel
        target_file.parent.mkdir(parents=True, exist_ok=True)
        with source_file.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f, delimiter=";"))
        header, data = rows[0], rows[1:]
        selected = data[args.offset : args.offset + args.rows_per_file]
        if len(selected) < args.rows_per_file:
            selected = data[: args.rows_per_file]
        if len(selected) < args.rows_per_file:
            raise RuntimeError(f"{source_file} has insufficient rows")
        with target_file.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(header)
            writer.writerows(selected)
        manifest.append(
            {
                "source": str(source_file),
                "target": str(target_file),
                "offset": args.offset,
                "rows": len(selected),
            }
        )
    manifest_path = args.target / "rl_disabled_proxy_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["source", "target", "offset", "rows"])
        writer.writeheader()
        writer.writerows(manifest)
    print(f"Wrote {len(manifest)} files to {args.target}")


if __name__ == "__main__":
    main()
