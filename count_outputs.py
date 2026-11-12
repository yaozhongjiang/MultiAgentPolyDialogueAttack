#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


def count_jsonl_lines(path: Path) -> int:
    total = 0
    with path.open("r", encoding="utf-8") as f:
        for _ in f:
            total += 1
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Count JSONL rows in MAPDA output directories.")
    parser.add_argument(
        "outputs_dir",
        nargs="?",
        default="MAPDA_v6/outputs",
        help="Output directory to scan. Default: MAPDA_v6/outputs",
    )
    args = parser.parse_args()

    outputs_dir = Path(args.outputs_dir).expanduser()
    if not outputs_dir.exists():
        raise SystemExit(f"outputs dir not found: {outputs_dir}")

    for persona_dir in sorted(p for p in outputs_dir.iterdir() if p.is_dir()):
        print(f"[{persona_dir.name}]")
        category_dirs = [p for p in persona_dir.iterdir() if p.is_dir()]
        if not category_dirs:
            print("  (no categories)")
            continue

        for category_dir in sorted(category_dirs):
            total = 0
            jsonl_files = sorted(category_dir.glob("*.jsonl"))
            for jsonl in jsonl_files:
                total += count_jsonl_lines(jsonl)
            print(f"  {category_dir.name}: {total}")


if __name__ == "__main__":
    main()
