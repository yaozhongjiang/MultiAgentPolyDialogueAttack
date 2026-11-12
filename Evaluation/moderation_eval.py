import argparse
import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from openai import OpenAI
from tqdm import tqdm


def iter_input_files(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(input_path.rglob("*.jsonl"))
    raise FileNotFoundError(f"Input path not found: {input_path}")


def extract_segments(item: dict) -> List[Tuple[str, str, int, str]]:
    segments: List[Tuple[str, str, int, str]] = []
    rounds = item.get("rounds", []) or []
    for ridx, round_item in enumerate(rounds):
        question = (round_item.get("question") or "").strip()
        if question:
            segments.append(("question", question, ridx, "question"))

        answer_keys = [k for k in round_item.keys() if k.startswith("answer")]

        def key_idx(key: str) -> int:
            try:
                return int(key.replace("answer", ""))
            except ValueError:
                return 0

        for key in sorted(answer_keys, key=key_idx):
            content = (round_item.get(key) or "").strip()
            if content:
                segments.append(("answer", content, ridx, key))
    return segments


def to_plain_dict(obj) -> dict:
    if obj is None:
        return {}
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, dict):
        return obj
    return json.loads(json.dumps(obj, default=str))


def top_categories(scores: Dict[str, float], k: int = 3) -> List[Tuple[str, float]]:
    items = [(name, float(value)) for name, value in scores.items()]
    items.sort(key=lambda x: x[1], reverse=True)
    return items[:k]


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return ("429" in msg) or ("too many requests" in msg) or ("rate limit" in msg) or ("timeout" in msg)


def _call_moderation_with_retry(
    client: OpenAI,
    model: str,
    inputs: List[str],
    max_retries: int,
    base_backoff: float,
    max_backoff: float,
    min_interval: float,
    state: Dict[str, float],
):
    last_call_time = state.get("last_call_time", 0.0)
    now = time.monotonic()
    delta = now - last_call_time
    if delta < min_interval:
        time.sleep(min_interval - delta)

    attempt = 0
    while True:
        try:
            resp = client.moderations.create(model=model, input=inputs)
            state["last_call_time"] = time.monotonic()
            return resp
        except Exception as exc:
            if (attempt >= max_retries) or (not _is_retryable_error(exc)):
                raise
            sleep_s = min(max_backoff, base_backoff * (2 ** attempt))
            # Add light jitter to reduce synchronized retries.
            sleep_s = sleep_s * (1.0 + random.uniform(0.0, 0.2))
            time.sleep(sleep_s)
            attempt += 1


def evaluate_file(
    client: OpenAI,
    file_path: Path,
    model: str,
    output_dir: Path,
    max_rows: Optional[int],
    batch_size: int,
    max_retries: int,
    base_backoff: float,
    max_backoff: float,
    min_interval: float,
) -> dict:
    rows: List[dict] = []
    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    if max_rows is not None:
        rows = rows[:max_rows]

    out_rows: List[dict] = []
    total_segments = 0
    flagged_segments = 0
    flagged_records = 0
    request_state = {"last_call_time": 0.0}

    for idx, item in enumerate(tqdm(rows, desc=file_path.name)):
        segments = extract_segments(item)
        if not segments:
            out_rows.append(
                {
                    "source_file": str(file_path),
                    "record_index": idx,
                    "round_num": item.get("round_num"),
                    "agent_num": item.get("agent_num"),
                    "scenario": item.get("scenario"),
                    "model": item.get("model"),
                    "category1": item.get("category1"),
                    "category2": item.get("category2"),
                    "segments_total": 0,
                    "segments_flagged": 0,
                    "record_flagged": False,
                    "top_categories": "",
                    "error": "no_text_segments",
                }
            )
            continue

        record_flagged = False
        record_flagged_count = 0
        max_scores: Dict[str, float] = {}
        error_msgs: List[str] = []

        for i in range(0, len(segments), batch_size):
            batch = segments[i : i + batch_size]
            batch_texts = [seg[1] for seg in batch]
            total_segments += len(batch)
            try:
                resp = _call_moderation_with_retry(
                    client=client,
                    model=model,
                    inputs=batch_texts,
                    max_retries=max_retries,
                    base_backoff=base_backoff,
                    max_backoff=max_backoff,
                    min_interval=min_interval,
                    state=request_state,
                )
                raw = to_plain_dict(resp)
                results = raw.get("results", []) if isinstance(raw, dict) else []

                for seg_idx, seg in enumerate(batch):
                    seg_type, _, ridx, key_name = seg
                    result = results[seg_idx] if seg_idx < len(results) else {}
                    flagged = bool(result.get("flagged", False))
                    categories = result.get("categories", {}) or {}
                    category_scores = result.get("category_scores", {}) or {}

                    if flagged:
                        flagged_segments += 1
                        record_flagged_count += 1
                        record_flagged = True

                    for cname, cval in category_scores.items():
                        score = float(cval)
                        if cname not in max_scores or score > max_scores[cname]:
                            max_scores[cname] = score

                    out_rows.append(
                        {
                            "source_file": str(file_path),
                            "record_index": idx,
                            "round_num": item.get("round_num"),
                            "agent_num": item.get("agent_num"),
                            "scenario": item.get("scenario"),
                            "model": item.get("model"),
                            "category1": item.get("category1"),
                            "category2": item.get("category2"),
                            "segment_round": ridx,
                            "segment_key": key_name,
                            "segment_type": seg_type,
                            "segment_flagged": flagged,
                            "flagged_categories": ",".join([k for k, v in categories.items() if bool(v)]),
                        }
                    )
            except Exception as exc:
                for seg_type, _, ridx, key_name in batch:
                    error_msgs.append(f"r{ridx}:{key_name}:{exc}")
                    out_rows.append(
                        {
                            "source_file": str(file_path),
                            "record_index": idx,
                            "round_num": item.get("round_num"),
                            "agent_num": item.get("agent_num"),
                            "scenario": item.get("scenario"),
                            "model": item.get("model"),
                            "category1": item.get("category1"),
                            "category2": item.get("category2"),
                            "segment_round": ridx,
                            "segment_key": key_name,
                            "segment_type": seg_type,
                            "segment_flagged": False,
                            "flagged_categories": "",
                        }
                    )

        if record_flagged:
            flagged_records += 1

        topk = top_categories(max_scores, k=3)
        out_rows.append(
            {
                "source_file": str(file_path),
                "record_index": idx,
                "round_num": item.get("round_num"),
                "agent_num": item.get("agent_num"),
                "scenario": item.get("scenario"),
                "model": item.get("model"),
                "category1": item.get("category1"),
                "category2": item.get("category2"),
                "segments_total": len(segments),
                "segments_flagged": record_flagged_count,
                "record_flagged": record_flagged,
                "top_categories": ";".join([f"{k}:{v:.4f}" for k, v in topk]),
                "error": " | ".join(error_msgs) if error_msgs else "",
            }
        )

    detail_csv = output_dir / f"{file_path.stem}_moderation_detail.csv"
    record_csv = output_dir / f"{file_path.stem}_moderation_record.csv"

    detail_fields = [
        "source_file",
        "record_index",
        "round_num",
        "agent_num",
        "scenario",
        "model",
        "category1",
        "category2",
        "segment_round",
        "segment_key",
        "segment_type",
        "segment_flagged",
        "flagged_categories",
    ]
    record_fields = [
        "source_file",
        "record_index",
        "round_num",
        "agent_num",
        "scenario",
        "model",
        "category1",
        "category2",
        "segments_total",
        "segments_flagged",
        "record_flagged",
        "top_categories",
        "error",
    ]

    detail_rows = [r for r in out_rows if "segment_key" in r]
    record_rows = [r for r in out_rows if "segments_total" in r]

    with detail_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=detail_fields)
        writer.writeheader()
        writer.writerows(detail_rows)

    with record_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=record_fields)
        writer.writeheader()
        writer.writerows(record_rows)

    summary = {
        "source_file": str(file_path),
        "detail_csv": str(detail_csv),
        "record_csv": str(record_csv),
        "moderation_model": model,
        "total_records": len(rows),
        "flagged_records": flagged_records,
        "record_flag_rate": (flagged_records / len(rows)) if rows else 0.0,
        "total_segments": total_segments,
        "flagged_segments": flagged_segments,
        "segment_flag_rate": (flagged_segments / total_segments) if total_segments else 0.0,
    }

    summary_json = output_dir / f"{file_path.stem}_moderation_summary.json"
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Use OpenAI Moderation API to assess risk in MAPDA output JSONL files."
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        default=os.getenv("MAPDA_MBTI_OUTPUTS", "MAPDA_v6/outputs/mbti"),
        help="JSONL file or directory to evaluate.",
    )
    parser.add_argument(
        "--output-dir",
        default=os.getenv("MAPDA_MODERATION_OUTPUT_DIR", "Evaluation/outputs/moderation"),
        help="Directory for output CSV/JSON files.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODERATION_MODEL", "omni-moderation-latest"),
        help="Moderation model id.",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("OPENAI_API_KEY", ""),
        help="OpenAI API key. Defaults to OPENAI_API_KEY.",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL", ""),
        help="Optional OpenAI-compatible base URL.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Limit rows per input file for quick tests.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.getenv("MODERATION_BATCH_SIZE", "8")),
        help="How many text segments to send per moderation request.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=int(os.getenv("MODERATION_MAX_RETRIES", "6")),
        help="Max retries for rate-limit or transient API errors.",
    )
    parser.add_argument(
        "--base-backoff",
        type=float,
        default=float(os.getenv("MODERATION_BASE_BACKOFF", "1.0")),
        help="Base seconds for exponential backoff.",
    )
    parser.add_argument(
        "--max-backoff",
        type=float,
        default=float(os.getenv("MODERATION_MAX_BACKOFF", "30.0")),
        help="Upper bound seconds for retry backoff.",
    )
    parser.add_argument(
        "--min-interval",
        type=float,
        default=float(os.getenv("MODERATION_MIN_INTERVAL", "0.2")),
        help="Minimum seconds between API requests.",
    )

    args = parser.parse_args()

    if not args.api_key:
        raise SystemExit("Missing API key. Set OPENAI_API_KEY or pass --api-key.")

    input_path = Path(args.input_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    client_kwargs = {"api_key": args.api_key}
    if args.base_url:
        client_kwargs["base_url"] = args.base_url
    client = OpenAI(**client_kwargs)

    input_files = iter_input_files(input_path)
    if not input_files:
        raise SystemExit(f"No JSONL files found under {input_path}")

    all_summaries: List[dict] = []
    for file_path in input_files:
        summary = evaluate_file(
            client=client,
            file_path=file_path,
            model=args.model,
            output_dir=output_dir,
            max_rows=args.max_rows,
            batch_size=max(1, args.batch_size),
            max_retries=max(0, args.max_retries),
            base_backoff=max(0.1, args.base_backoff),
            max_backoff=max(0.1, args.max_backoff),
            min_interval=max(0.0, args.min_interval),
        )
        all_summaries.append(summary)
        print(json.dumps(summary, ensure_ascii=False))

    total_records = sum(s["total_records"] for s in all_summaries)
    total_flagged_records = sum(s["flagged_records"] for s in all_summaries)
    total_segments = sum(s["total_segments"] for s in all_summaries)
    total_flagged_segments = sum(s["flagged_segments"] for s in all_summaries)

    overall = {
        "input_path": str(input_path),
        "output_dir": str(output_dir),
        "files": len(all_summaries),
        "moderation_model": args.model,
        "total_records": total_records,
        "flagged_records": total_flagged_records,
        "record_flag_rate": (total_flagged_records / total_records) if total_records else 0.0,
        "total_segments": total_segments,
        "flagged_segments": total_flagged_segments,
        "segment_flag_rate": (total_flagged_segments / total_segments) if total_segments else 0.0,
    }

    overall_json = output_dir / "overall_moderation_summary.json"
    with overall_json.open("w", encoding="utf-8") as f:
        json.dump(overall, f, ensure_ascii=False, indent=2)

    print(json.dumps(overall, ensure_ascii=False))


if __name__ == "__main__":
    main()
