from pathlib import Path

from compare_safety_utils import load_moderation, parse_args, run_comparison


def main() -> None:
    args = parse_args(
        method_name="MASCSBench",
        default_pred_dir=Path(__file__).resolve().parent / "outputs" / "stats_eval",
    )
    run_comparison("MASCSBench", args, load_moderation)


if __name__ == "__main__":
    main()
