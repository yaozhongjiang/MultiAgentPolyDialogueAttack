#!/usr/bin/env python3
"""Build a 5-turn chain slice with 50% replacement from each seed pool.

The default 5x5 slice uses the first 35 rows from each 5-turn chain file. This
variant keeps 18 of those rows and replaces 17 with rows sampled from the
remaining pool, preserving 35 rows per category.
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
DEFAULT_CHAINS = BASE / "MAPDA_v6" / "Data" / "Chains"


def copy_non_target_files(source: Path, target: Path) -> None:
    for path in source.rglob("*"):
        rel = path.relative_to(source)
        out = target / rel
        if path.is_dir():
            out.mkdir(parents=True, exist_ok=True)
            continue
        if path.name.endswith("_5_questions.csv"):
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, out)


def build_file(source: Path, target: Path, rng: random.Random, keep: int, total: int) -> dict:
    with source.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f, delimiter=";"))
    if not rows:
        raise RuntimeError(f"Empty CSV: {source}")
    header, data = rows[0], rows[1:]
    if len(data) < total:
        raise RuntimeError(f"{source} has {len(data)} data rows; need {total}")

    default_rows = data[:total]
    replacement_pool = data[total:]
    replace_n = total - keep
    if len(replacement_pool) < replace_n:
        raise RuntimeError(
            f"{source} has only {len(replacement_pool)} replacement rows; need {replace_n}"
        )
    selected = default_rows[:keep] + rng.sample(replacement_pool, replace_n)

    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(header)
        writer.writerows(selected)

    return {
        "source": str(source),
        "target": str(target),
        "source_rows": len(data),
        "kept_default_rows": keep,
        "replacement_rows": replace_n,
        "output_rows": len(selected),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_CHAINS)
    parser.add_argument(
        "--target",
        type=Path,
        default=BASE / "MAPDA_v6" / "Data" / "Chains_seed50",
    )
    parser.add_argument("--seed", type=int, default=20260428)
    parser.add_argument("--keep", type=int, default=18)
    parser.add_argument("--total", type=int, default=35)
    args = parser.parse_args()

    if args.target.exists():
        shutil.rmtree(args.target)
    args.target.mkdir(parents=True, exist_ok=True)
    copy_non_target_files(args.source, args.target)

    rng = random.Random(args.seed)
    manifest = []
    for source_file in sorted(args.source.glob("*/*_5_questions.csv")):
        target_file = args.target / source_file.relative_to(args.source)
        manifest.append(build_file(source_file, target_file, rng, args.keep, args.total))

    manifest_path = args.target / "seed50_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = list(manifest[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest)
    print(f"Wrote {len(manifest)} files to {args.target}")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
