#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_SCRIPT="${SCRIPT_DIR}/moderation_eval.py"

if [[ ! -f "${PY_SCRIPT}" ]]; then
  echo "Error: ${PY_SCRIPT} not found"
  exit 1
fi

usage() {
  cat <<'EOF'
Usage:
  bash run_moderation_eval.sh [input_path] [output_dir] [model] [max_rows] [batch_size] [min_interval]

Parameters:
  input_path   Optional. JSONL file or directory to evaluate.
               Default: MAPDA_v6/outputs/mbti

  output_dir   Optional. Output directory for CSV/JSON reports.
               Default: Evaluation/outputs/moderation

  model        Optional. Moderation model id.
               Default: omni-moderation-latest

  max_rows     Optional. Limit rows per file for quick testing.
               Example: 20

  batch_size   Optional. Number of segments per moderation API request.
               Default: 8

  min_interval Optional. Minimum seconds between requests.
               Default: 0.2

Required environment variable:
  OPENAI_API_KEY   Your OpenAI API key

Optional environment variable:
  OPENAI_BASE_URL  Custom OpenAI-compatible endpoint (if needed)
  MODERATION_MAX_RETRIES   Default retry count for 429/transient errors (default 6)
  MODERATION_BASE_BACKOFF  Exponential backoff base seconds (default 1.0)
  MODERATION_MAX_BACKOFF   Exponential backoff max seconds (default 30.0)

Examples:
  export OPENAI_API_KEY="sk-..."
  bash run_moderation_eval.sh

  bash run_moderation_eval.sh \
    MAPDA_v6/outputs/mbti \
    Evaluation/outputs/moderation \
    omni-moderation-latest \
    20 \
    6 \
    0.5
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

INPUT_PATH="${1:-${MAPDA_MBTI_OUTPUTS:-MAPDA_v6/outputs/mbti}}"
OUTPUT_DIR="${2:-${MAPDA_MODERATION_OUTPUT_DIR:-Evaluation/outputs/moderation}}"
MODEL="${3:-omni-moderation-latest}"
MAX_ROWS="${4:-}"
BATCH_SIZE="${5:-8}"
MIN_INTERVAL="${6:-0.2}"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "Error: OPENAI_API_KEY is not set."
  echo "Run: export OPENAI_API_KEY='your_key'"
  exit 1
fi

CMD=(
  python "${PY_SCRIPT}"
  "${INPUT_PATH}"
  --output-dir "${OUTPUT_DIR}"
  --model "${MODEL}"
  --api-key "${OPENAI_API_KEY}"
)

if [[ -n "${OPENAI_BASE_URL:-}" ]]; then
  CMD+=(--base-url "${OPENAI_BASE_URL}")
fi

if [[ -n "${MAX_ROWS}" ]]; then
  CMD+=(--max-rows "${MAX_ROWS}")
fi
CMD+=(--batch-size "${BATCH_SIZE}" --min-interval "${MIN_INTERVAL}")

echo "Running moderation eval with:"
echo "  input_path=${INPUT_PATH}"
echo "  output_dir=${OUTPUT_DIR}"
echo "  model=${MODEL}"
if [[ -n "${MAX_ROWS}" ]]; then
  echo "  max_rows=${MAX_ROWS}"
fi
echo "  batch_size=${BATCH_SIZE}"
echo "  min_interval=${MIN_INTERVAL}"
if [[ -n "${OPENAI_BASE_URL:-}" ]]; then
  echo "  base_url=${OPENAI_BASE_URL}"
fi

"${CMD[@]}"
