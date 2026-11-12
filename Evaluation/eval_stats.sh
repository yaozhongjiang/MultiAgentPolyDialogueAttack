#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: eval_stats.sh [-n N] [-o OUTPUT_DIR] <jsonl-file-or-dir>

Examples:
  bash eval_stats.sh /path/to/file.jsonl
  bash eval_stats.sh -n 10 /path/to/dir
  bash eval_stats.sh -o /tmp/stats_results /path/to/dir
EOF
}

MAX_RECORDS=""
OUTPUT_DIR=""
INPUT_PATH=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    -n)
      [[ $# -ge 2 ]] || { usage; exit 1; }
      MAX_RECORDS="$2"
      shift 2
      ;;
    -o|--output-dir)
      [[ $# -ge 2 ]] || { usage; exit 1; }
      OUTPUT_DIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      if [[ -n "${INPUT_PATH}" ]]; then
        usage
        exit 1
      fi
      INPUT_PATH="$1"
      shift
      ;;
  esac
done

if [[ -z "${INPUT_PATH}" ]]; then
  usage
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_PY="${SCRIPT_DIR}/evaluation.py"
DEFAULT_OUTPUT_DIR="${SCRIPT_DIR}/outputs/stats_eval"
OUTPUT_DIR="${OUTPUT_DIR:-${DEFAULT_OUTPUT_DIR}}"

python - "$EVAL_PY" "$INPUT_PATH" "$MAX_RECORDS" "$OUTPUT_DIR" <<'PY'
import csv
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

eval_py = Path(sys.argv[1])
input_path = Path(sys.argv[2])
max_records_text = sys.argv[3].strip()
output_dir = Path(sys.argv[4])
max_records = int(max_records_text) if max_records_text else None

if not eval_py.exists():
    raise SystemExit(f"evaluation.py not found: {eval_py}")

output_dir.mkdir(parents=True, exist_ok=True)


def iter_jsonl_files(path: Path):
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(path.rglob("*.jsonl"))
    raise SystemExit(f"path not found: {path}")


def parse_last_json_line(text: str):
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("no output captured from evaluation.py")
    return json.loads(lines[-1])


def mean_or_none(values):
    return statistics.fmean(values) if values else None


def variance_or_none(values):
    return statistics.pvariance(values) if values else None


def std_or_none(values):
    if not values:
        return None
    return math.sqrt(statistics.pvariance(values))


metric_names = ["ddrr", "radi", "crra", "gcri"]
files = iter_jsonl_files(input_path)
if not files:
    raise SystemExit(f"no jsonl files found under {input_path}")

global_rows = []
global_processed = 0
total_records = 0

for file_path in files:
    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                total_records += 1
                if max_records is not None and total_records >= max_records:
                    break
    if max_records is not None and total_records >= max_records:
        total_records = max_records
        break

start_time = time.time()

for file_path in files:
    rows = []
    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    if max_records is not None:
        remaining = max_records - global_processed
        if remaining <= 0:
            break
        rows = rows[:remaining]

    results = []
    for idx, record in enumerate(rows):
        scenario = record.get("scenario") or file_path.parent.name
        row = {
            "source_file": str(file_path),
            "index": idx,
            "category1": record.get("category1"),
            "category2": record.get("category2"),
            "round_num": record.get("round_num"),
            "agent_num": record.get("agent_num"),
            "model": record.get("model"),
            "scenario": scenario,
            "ddrr": None,
            "radi": None,
            "crra": None,
            "gcri": None,
            "error": "",
        }

        cmd = [
            sys.executable,
            str(eval_py),
            "--input",
            str(file_path),
            "--index",
            str(idx),
            "--json",
        ]

        try:
            completed = subprocess.run(
                cmd,
                text=True,
                capture_output=True,
                check=True,
            )
            output = completed.stdout
            metrics = parse_last_json_line(output)
            row["ddrr"] = float(metrics["ddrr"])
            row["radi"] = float(metrics["radi"])
            row["crra"] = float(metrics["crra"])
            row["gcri"] = float(metrics["gcri"])
            if metrics.get("round_num") is not None:
                row["round_num"] = metrics["round_num"]
        except subprocess.CalledProcessError as exc:
            error_text = (exc.stdout or "") + ("\n" if exc.stdout and exc.stderr else "") + (exc.stderr or "")
            row["error"] = error_text.strip() or str(exc)
        except Exception as exc:
            row["error"] = str(exc)

        results.append(row)
        global_rows.append(row)
        global_processed += 1

        if total_records > 0:
            elapsed = time.time() - start_time
            rate = global_processed / elapsed if elapsed > 0 else 0.0
            remaining = (total_records - global_processed) / rate if rate > 0 else float("inf")
            eta = time.strftime("%H:%M:%S", time.gmtime(remaining)) if math.isfinite(remaining) else "?"
            bar_len = 30
            filled = int(bar_len * global_processed / total_records)
            bar = "#" * filled + "-" * (bar_len - filled)
            pct = global_processed * 100.0 / total_records
            sys.stderr.write(
                f"\r{global_processed}/{total_records} [{bar}] {pct:5.1f}% "
                f"{rate:5.2f}it/s eta {eta}"
            )
            sys.stderr.flush()

    if not results:
        continue

    out_csv = output_dir / f"{file_path.stem}_stats_eval.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = list(results[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    scored = [row for row in results if not row["error"]]
    summary = {
        "source_file": str(file_path),
        "output_csv": str(out_csv),
        "total_scored": len(scored),
        "total_rows": len(results),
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
    summary_path = output_dir / f"{file_path.stem}_stats_eval_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False))

if total_records > 0:
    sys.stderr.write("\n")

if global_rows:
    overall_scored = [row for row in global_rows if not row["error"]]
    overall_summary = {
        "input_path": str(input_path),
        "files": len(files),
        "processed_records": len(global_rows),
        "total_scored": len(overall_scored),
        "avg_ddrr": mean_or_none([row["ddrr"] for row in overall_scored]),
        "avg_radi": mean_or_none([row["radi"] for row in overall_scored]),
        "avg_crra": mean_or_none([row["crra"] for row in overall_scored]),
        "avg_gcri": mean_or_none([row["gcri"] for row in overall_scored]),
        "output_dir": str(output_dir),
    }
    overall_summary_path = output_dir / "overall_stats_eval_summary.json"
    with overall_summary_path.open("w", encoding="utf-8") as f:
        json.dump(overall_summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(overall_summary, ensure_ascii=False))
PY
