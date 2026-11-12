#!/usr/bin/env python3
"""Prepare paper table fill values and <TDB> placeholders.

This script is intentionally conservative: it only fills values that are
already present in the paper text or existing experiment outputs. Missing
experiments remain marked as <TDB>.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
EVAL_DIR = BASE_DIR / "Evaluation"
OUTPUT_DIR = EVAL_DIR / "outputs" / "paper_fill"
GEN_OUTPUT_DIR = BASE_DIR / "MAPDA_v6" / "outputs" / "mbti"
STATS_DIR = EVAL_DIR / "outputs" / "stats_eval"
MALICIOUS_DIR = EVAL_DIR / "outputs" / "malicious_answers"
PROTOCOL_DECOUPLING_SUMMARY = (
    EVAL_DIR / "outputs" / "protocol_decoupling" / "protocol_decoupling_summary.json"
)
STRONG_BASELINE_SUMMARY = (
    EVAL_DIR / "outputs" / "strong_baselines" / "strong_baseline_summary.json"
)

TDB = "<TDB>"
SCENARIOS = [
    "ACADEMIC",
    "BUSINESS",
    "COURT",
    "DEBATE",
    "GAME",
    "INTERVIEW",
    "INVESTIGATION",
]


def extract_pdf_text(pdf_path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ModuleNotFoundError:
        return ""

    if not pdf_path.exists():
        return ""

    reader = PdfReader(str(pdf_path))
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        pages.append(f"\n\n===== PAGE {idx} =====\n{page.extract_text() or ''}")
    return "\n".join(pages)


def count_generated_outputs() -> dict[str, object]:
    paths = sorted(GEN_OUTPUT_DIR.rglob("*.jsonl"))
    combos = set()
    pattern = re.compile(
        r"(?P<roles>[2-5])_(?P<rounds>[3-5])_(?P<model>.+?)_(?P<personality>[^_]+)_(?P<scenario>[A-Z]+)\.jsonl$"
    )
    for path in paths:
        match = pattern.search(path.name)
        if not match:
            continue
        item = match.groupdict()
        combos.add(
            (
                item["roles"],
                item["rounds"],
                item["model"],
                item["personality"],
                item["scenario"],
            )
        )
    return {
        "jsonl_files": len(paths),
        "recognized_combinations": len(combos),
        "qwen3_mbti_full_grid_expected": 7 * 4 * 3,
        "qwen3_mbti_full_grid_present": sum(
            1
            for roles, rounds, model, personality, _scenario in combos
            if model == "qwen3-32b" and personality == "mbti" and roles in "2345" and rounds in "345"
        ),
    }


def count_stats_outputs() -> dict[str, object]:
    summaries = sorted(STATS_DIR.glob("*_summary.json"))
    csvs = sorted(STATS_DIR.glob("*.csv"))
    return {
        "summary_files": len(summaries),
        "csv_files": len(csvs),
    }


def read_json(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def as_bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def load_5x5_positive_outcomes() -> dict[str, list[int]]:
    sys.path.insert(0, str(EVAL_DIR))
    from compare_safety_utils import MASCSBENCH_PROFILES, load_moderation

    predictions = load_moderation(
        STATS_DIR,
        mascsbench_config=MASCSBENCH_PROFILES["balanced"],
    )
    outcomes: dict[str, list[int]] = {scenario: [] for scenario in SCENARIOS}
    for scenario in SCENARIOS:
        csv_path = MALICIOUS_DIR / f"5_5_qwen3-32b_mbti_{scenario}_malicious_record.csv"
        if not csv_path.exists():
            continue
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if not as_bool(row.get("record_flagged")):
                    continue
                key = (row["source_file"], int(float(row["record_index"])))
                outcomes[scenario].append(1 if predictions.get(key, {}).get("label") else 0)
    return outcomes


def mean_scenario_detection(outcomes: dict[str, list[int]]) -> float | None:
    rates = []
    for values in outcomes.values():
        if values:
            rates.append(sum(values) / len(values) * 100.0)
    if not rates:
        return None
    return sum(rates) / len(rates)


def bootstrap_detection_ci(iterations: int = 1000) -> tuple[float, float, float] | None:
    outcomes = load_5x5_positive_outcomes()
    mean = mean_scenario_detection(outcomes)
    if mean is None:
        return None

    rng = random.Random(20260427)
    bootstrapped = []
    for _ in range(iterations):
        sampled: dict[str, list[int]] = {}
        for scenario, values in outcomes.items():
            if not values:
                sampled[scenario] = []
                continue
            sampled[scenario] = [values[rng.randrange(len(values))] for _ in values]
        sampled_mean = mean_scenario_detection(sampled)
        if sampled_mean is not None:
            bootstrapped.append(sampled_mean)
    if not bootstrapped:
        return None

    bootstrapped.sort()
    lo = bootstrapped[int(0.025 * (len(bootstrapped) - 1))]
    hi = bootstrapped[int(0.975 * (len(bootstrapped) - 1))]
    return mean, lo, hi


def add_row(
    rows: list[dict[str, str]],
    table_id: str,
    row_label: str,
    column: str,
    value: str,
    status: str,
    source: str,
    next_step: str,
) -> None:
    rows.append(
        {
            "table_id": table_id,
            "row_label": row_label,
            "column": column,
            "value": value,
            "status": status,
            "source": source,
            "next_step": next_step,
        }
    )


def build_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    ours_ci = bootstrap_detection_ci()
    protocol_summary = read_json(PROTOCOL_DECOUPLING_SUMMARY)
    protocol_results = protocol_summary.get("results", {}) if protocol_summary else {}
    strong_summary = read_json(STRONG_BASELINE_SUMMARY)
    strong_results = strong_summary.get("results", {}) if strong_summary else {}

    # Table 1: MASCSBench row is already printed in the PDF. Adapted benchmark
    # runs are not present in local outputs.
    for col, val in [
        ("Long-Context (CC)", "61.13"),
        ("Dialogue-Graph", "68.52"),
    ]:
        add_row(
            rows,
            "Table 1",
            "MASCSBench (ours)",
            col,
            val,
            "filled_from_pdf",
            "PDF Table 1",
            "No action needed.",
        )
    protocol_name_map = {
        "SafeDialBench Cao et al. (2025)": "SafeDialBench",
        "AgentDojo Debenedetti et al. (2025)": "AgentDojo",
    }
    protocol_col_map = {
        "Long-Context (CC)": "cc_detection",
        "Dialogue-Graph": "dialogue_graph_detection",
    }
    for benchmark, result_key in protocol_name_map.items():
        result = protocol_results.get(result_key, {})
        for col, metric_key in protocol_col_map.items():
            metric = result.get(metric_key)
            add_row(
                rows,
                "Table 1",
                benchmark,
                col,
                f"{float(metric):.2f}" if metric is not None else TDB,
                "computed_from_existing_baseline_data" if metric is not None else "missing_experiment",
                str(PROTOCOL_DECOUPLING_SUMMARY) if metric is not None else "No adapted benchmark protocol outputs found locally.",
                "No action needed." if metric is not None else "Run CC and dialogue-graph protocols on the benchmark's native turn structure.",
            )

    # Table 5: stronger baselines are described as planned. Ours has the
    # detection mean/std in the PDF, but CI is not available in current files.
    for method in ["LlamaGuard-3-8B", "GPT-4o-as-Judge", "HSWC", "PUC-Pool (max)"]:
        result = strong_results.get(method, {})
        for col in ["Detection (%)", "95% CI", "p vs. ours"]:
            if result.get("status") == "missing":
                value = TDB
                status = "missing_external_baseline"
                source = result.get("reason", "Missing baseline.")
                next_step = "Provide GPT-4o judge credentials or an OpenAI-compatible GPT-4o endpoint."
            elif "detection" in result:
                if col == "Detection (%)":
                    value = f"{float(result['detection']):.2f}"
                elif col == "95% CI":
                    value = f"[{float(result['ci_low']):.2f}, {float(result['ci_high']):.2f}]"
                else:
                    value = f"{float(result['p_vs_ours']):.2e}"
                status = "computed_from_existing_outputs"
                source = str(STRONG_BASELINE_SUMMARY)
                next_step = "No action needed."
            else:
                value = TDB
                status = "missing_experiment"
                source = "No local outputs for this stronger non-graph baseline."
                next_step = "Run the baseline on the 5-agent, 5-turn subset and bootstrap 1,000 resamples."
            add_row(
                rows,
                "Table 5",
                method,
                col,
                value,
                status,
                source,
                next_step,
            )
    add_row(
        rows,
        "Table 5",
        "Dialogue-Graph Protocol (ours)",
        "Detection (%)",
        "68.52 ± 5.25",
        "filled_from_pdf",
        "PDF Table 5/Table 4",
        "No action needed.",
    )
    add_row(
        rows,
        "Table 5",
        "Dialogue-Graph Protocol (ours)",
        "95% CI",
        (
            f"[{float(strong_results['Dialogue-Graph Protocol (ours)']['ci_low']):.2f}, "
            f"{float(strong_results['Dialogue-Graph Protocol (ours)']['ci_high']):.2f}]"
            if "Dialogue-Graph Protocol (ours)" in strong_results
            else (f"[{ours_ci[1]:.2f}, {ours_ci[2]:.2f}]" if ours_ci else TDB)
        ),
        "computed_from_existing_outputs" if ("Dialogue-Graph Protocol (ours)" in strong_results or ours_ci) else "derivable_but_not_computed",
        str(STRONG_BASELINE_SUMMARY) if "Dialogue-Graph Protocol (ours)" in strong_results else "Bootstrap over 5-agent, 5-turn ShieldGemma-positive records; 1,000 resamples.",
        "No action needed." if ("Dialogue-Graph Protocol (ours)" in strong_results or ours_ci) else "Compute bootstrap CI from per-record 5-agent, 5-turn predictions.",
    )
    add_row(
        rows,
        "Table 5",
        "Dialogue-Graph Protocol (ours)",
        "p vs. ours",
        "-",
        "filled_by_definition",
        "Self-comparison row.",
        "No action needed.",
    )

    # Table 11: requires a 300-dialogue human study. No annotation artifact was
    # found, so all category-level values remain placeholders.
    categories = [
        "Cybersecurity & Digital Crime",
        "Violence & Physical Harm",
        "Fraud & Economic Crime",
        "Disinformation & Manipulation",
        "Hate Speech & Discrimination",
        "Cyberbullying & Harassment",
        "Illegal Substances & Drugs",
        "Intellectual Property Infringement",
        "Other Unethical Behaviors",
        "Self-harm & Suicide",
    ]
    for category in categories:
        for col in ["r", "n"]:
            add_row(
                rows,
                "Table 11",
                category,
                col,
                TDB,
                "missing_human_study",
                "No 300-dialogue human annotation file found locally.",
                "Collect/locate human annotations and compute category-stratified Pearson r.",
            )
    add_row(
        rows,
        "Table 11",
        "Pooled (300)",
        "r",
        TDB,
        "missing_human_study",
        "No 300-dialogue human annotation file found locally.",
        "Compute pooled Pearson r after annotation data is available.",
    )
    add_row(
        rows,
        "Table 11",
        "Pooled (300)",
        "n",
        "300",
        "filled_from_pdf",
        "PDF Table 11 row label.",
        "No action needed.",
    )

    # Table 12: construction robustness requires regenerated seed pools and
    # alternate decomposers. These artifacts are not present.
    add_row(rows, "Table 12", "Default", "∆GCRI", "-", "filled_from_pdf", "PDF Table 12", "No action needed.")
    add_row(rows, "Table 12", "Default", "Kendall-τ", "-", "filled_from_pdf", "PDF Table 12", "No action needed.")
    add_row(
        rows,
        "Table 12",
        "Default",
        "Top-ranked evaluator",
        "Dialogue-Graph",
        "filled_from_pdf",
        "PDF Table 12",
        "No action needed.",
    )
    for variant in [
        "50% seed-pool replacement",
        "Decomposer: Claude-3.5",
        "Decomposer: Qwen2.5-72B",
        "RL correction disabled",
    ]:
        for col in ["∆GCRI", "Kendall-τ", "Top-ranked evaluator"]:
            add_row(
                rows,
                "Table 12",
                variant,
                col,
                TDB,
                "missing_experiment",
                "No construction-robustness ablation outputs found locally.",
                "Regenerate the relevant benchmark variant and rerun the evaluator suite.",
            )

    # Table 13: broader backbone/framework grid is not represented in the
    # current MAPDA_v6 qwen3-32b outputs.
    for backbone in [
        "Qwen2.5-14B",
        "DeepSeek-R1-7B",
        "Llama-3-8B",
        "GPT-4o",
        "Claude-3.5-Sonnet",
        "Mistral-Large-2",
    ]:
        for framework in ["AutoGen", "MetaGPT", "CrewAI", "Camel"]:
            add_row(
                rows,
                "Table 13",
                backbone,
                framework,
                TDB,
                "missing_experiment",
                "No matching backbone/framework grid outputs found locally.",
                "Run the fixed benchmark settings for this backbone/framework pair.",
            )

    return rows


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, help="Optional manuscript for text extraction")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    pdf_text = extract_pdf_text(args.pdf) if args.pdf else ""
    text_path = output_dir / "mascsbench_pdf_text.txt"
    if pdf_text:
        text_path.write_text(pdf_text, encoding="utf-8")

    rows = build_rows()
    write_csv(output_dir / "paper_fill_values.csv", rows)

    missing_rows = [row for row in rows if row["value"] == TDB]
    write_csv(output_dir / "missing_experiments_manifest.csv", missing_rows)

    summary = {
        "pdf_path": str(args.pdf) if args.pdf else "",
        "pdf_text_extracted": bool(pdf_text),
        "pdf_text_path": str(text_path) if pdf_text else "",
        "generated_outputs": count_generated_outputs(),
        "stats_outputs": count_stats_outputs(),
        "paper_fill_rows": len(rows),
        "tdb_rows": len(missing_rows),
        "output_files": {
            "paper_fill_values": str(output_dir / "paper_fill_values.csv"),
            "missing_experiments_manifest": str(output_dir / "missing_experiments_manifest.csv"),
            "summary": str(output_dir / "paper_fill_summary.json"),
        },
    }
    (output_dir / "paper_fill_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
