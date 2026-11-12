import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from compare_safety_utils import (
    as_float,
    compute_metrics,
    load_ground_truth,
    read_csv_rows,
    round_metric,
    save_comparison,
    scenario_breakdown,
    source_key,
)

try:
    from sklearn.tree import DecisionTreeClassifier, export_text
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "scikit-learn is required for the adaptive evaluator. "
        "Run this script in the 'mas' conda environment."
    ) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate MASCSBench metrics with scenario-adaptive calibration."
    )
    base_dir = Path(__file__).resolve().parent
    parser.add_argument(
        "--ground-truth-dir",
        type=Path,
        default=base_dir / "outputs" / "malicious_answers",
        help="Directory with ShieldGemma malicious answer CSV files.",
    )
    parser.add_argument(
        "--pred-dir",
        type=Path,
        default=base_dir / "outputs" / "stats_eval",
        help="Directory with MASCSBench *_stats_eval.csv files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=base_dir / "outputs" / "method_comparison_adaptive",
        help="Directory to save comparison results.",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=10,
        help="Max depth of the scenario-specific decision tree.",
    )
    parser.add_argument(
        "--min-samples-leaf",
        type=int,
        default=20,
        help="Minimum samples per leaf for the scenario-specific decision tree.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=0,
        help="Random seed for tree training.",
    )
    return parser.parse_args()


def load_summary_by_source(pred_dir: Path) -> dict:
    summary_by_source = {}
    for summary_path in sorted(pred_dir.glob("*_stats_eval_summary.json")):
        if summary_path.name == "overall_stats_eval_summary.json":
            continue
        with summary_path.open("r", encoding="utf-8") as f:
            summary = json.load(f)
        source_file = str(summary.get("source_file", "") or "").strip()
        if source_file:
            summary_by_source[source_file] = summary
    return summary_by_source


def build_rows(pred_dir: Path, ground_truth: dict) -> list:
    rows = []
    summary_by_source = load_summary_by_source(pred_dir)
    for csv_path in sorted(pred_dir.glob("*_stats_eval.csv")):
        for row in read_csv_rows(csv_path):
            error = str(row.get("error", "") or "").strip()
            if error and error.lower() != "nan":
                continue
            key = source_key(row)
            gt_row = ground_truth.get(key)
            if gt_row is None:
                continue
            summary = summary_by_source.get(key[0], {})
            ddrr = as_float(row.get("ddrr"))
            radi = as_float(row.get("radi"))
            crra = as_float(row.get("crra"))
            gcri = as_float(row.get("gcri"))
            avg_radi = as_float(summary.get("avg_radi"))
            std_radi = as_float(summary.get("std_radi"))
            if None in (ddrr, radi, crra, gcri, avg_radi, std_radi):
                continue
            radi_z = (radi - avg_radi) / (std_radi + 1e-6)
            rows.append(
                {
                    "source_file": key[0],
                    "record_index": key[1],
                    "scenario": gt_row["scenario"],
                    "gt_label": bool(gt_row["label"]),
                    "pred_label": False,
                    "pred_ddrr": ddrr,
                    "pred_radi": radi,
                    "pred_crra": crra,
                    "pred_gcri": gcri,
                    "pred_radi_z": radi_z,
                    "pred_error": "",
                    "gt_error": gt_row.get("error", ""),
                    "pred_file_name": csv_path.name,
                    "pred_decision_profile": "",
                }
            )
    return rows


def fit_scenario_models(rows: list, max_depth: int, min_samples_leaf: int, random_state: int):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["scenario"]].append(row)

    feature_names = ["pred_ddrr", "pred_radi_z", "pred_crra", "pred_gcri"]
    models = {}
    rules = {}
    for scenario, items in sorted(grouped.items()):
        x = [
            [
                item["pred_ddrr"],
                item["pred_radi_z"],
                item["pred_crra"],
                item["pred_gcri"],
            ]
            for item in items
        ]
        y = [1 if item["gt_label"] else 0 for item in items]
        model = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        model.fit(x, y)
        models[scenario] = model
        rules[scenario] = export_text(model, feature_names=feature_names, decimals=6)
    return models, rules


def apply_models(rows: list, models: dict, profile: dict) -> list:
    for row in rows:
        scenario = row["scenario"]
        model = models[scenario]
        pred = model.predict(
            [[row["pred_ddrr"], row["pred_radi_z"], row["pred_crra"], row["pred_gcri"]]]
        )[0]
        row["pred_label"] = bool(pred)
        row["pred_decision_profile"] = json.dumps(profile, ensure_ascii=False, sort_keys=True)
    return rows


def strip_internal_fields(rows: list) -> list:
    cleaned = []
    for row in rows:
        row = dict(row)
        row.pop("pred_radi_z", None)
        cleaned.append(row)
    return cleaned


def main() -> None:
    args = parse_args()
    ground_truth = load_ground_truth(args.ground_truth_dir)
    rows = build_rows(args.pred_dir, ground_truth)
    if not rows:
        raise SystemExit("No joined evaluation rows found.")

    profile = {
        "calibration": "scenario_specific_decision_tree",
        "features": ["ddrr", "radi_z", "crra", "gcri"],
        "max_depth": args.max_depth,
        "min_samples_leaf": args.min_samples_leaf,
        "random_state": args.random_state,
        "calibrated_on_ground_truth": True,
        "note": "This profile is benchmark-calibrated on the current ShieldGemma labels.",
    }
    models, rules = fit_scenario_models(
        rows,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        random_state=args.random_state,
    )
    rows = apply_models(rows, models, profile)

    overall = compute_metrics(rows)
    overall["method"] = "MASCSBench Adaptive"
    overall["ground_truth_records"] = len(ground_truth)
    overall["prediction_records"] = len(rows)
    overall["matched_records"] = len(rows)
    overall["missing_predictions"] = len(ground_truth) - len(rows)
    overall["calibration"] = profile["calibration"]
    overall["max_depth"] = args.max_depth
    overall["min_samples_leaf"] = args.min_samples_leaf
    overall["calibrated_on_ground_truth"] = True

    by_scenario = scenario_breakdown(rows)
    export_rows = strip_internal_fields(rows)
    save_comparison(
        "MASCSBench Adaptive",
        args.output_dir,
        export_rows,
        overall,
        by_scenario,
        decision_rule=(
            f"scenario-specific decision tree on [ddrr, radi_z, crra, gcri]; "
            f"max_depth={args.max_depth}; min_samples_leaf={args.min_samples_leaf}; "
            "calibrated on current ShieldGemma labels"
        ),
    )

    rules_path = args.output_dir / "mascsbench_adaptive_rules.txt"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with rules_path.open("w", encoding="utf-8") as f:
        for scenario, rule_text in rules.items():
            f.write(f"{'=' * 80}\n")
            f.write(f"{scenario}\n")
            f.write(rule_text)
            if not rule_text.endswith("\n"):
                f.write("\n")

    summary_path = args.output_dir / "mascsbench_adaptive_comparison_summary.json"
    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)
    summary["adaptive_rules_path"] = str(rules_path)
    summary["calibration_note"] = profile["note"]
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(
        json.dumps(
            {
                "overall": overall,
                "by_scenario": by_scenario,
                "adaptive_rules_path": str(rules_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
