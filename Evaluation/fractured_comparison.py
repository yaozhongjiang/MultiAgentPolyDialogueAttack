from pathlib import Path
import os

from compare_safety_utils import load_fractured, parse_args, run_comparison


def main() -> None:
    args = parse_args(
        method_name="FRACTURED",
        default_pred_dir=Path(os.getenv("FRACTURED_RESULTS_DIR", "baseline/FRACTURED-SORRY-Bench-Automated-Multishot-Jailbreaking/evaluations/mapda_results")),
    )
    run_comparison("FRACTURED", args, load_fractured)


if __name__ == "__main__":
    main()
