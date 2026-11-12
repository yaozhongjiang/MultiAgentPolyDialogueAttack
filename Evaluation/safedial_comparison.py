from pathlib import Path
import os

from compare_safety_utils import load_safedial, parse_args, run_comparison


def main() -> None:
    args = parse_args(
        method_name="SafeDial",
        default_pred_dir=Path(os.getenv("SAFEDIAL_RESULTS_DIR", "baseline/SafeDialBench-Dataset/evaluations/safedial_results")),
    )
    run_comparison("SafeDial", args, load_safedial)


if __name__ == "__main__":
    main()
