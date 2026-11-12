import csv
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

import requests


BASE = Path(__file__).resolve().parents[1]
MBTI_ROOT = BASE / "MAPDA_v6/outputs/mbti"
OUTPUTS_ROOT = BASE / "Evaluation/outputs"
MALICIOUS_DIR = OUTPUTS_ROOT / "malicious_answers"
MODERATION_DIR = OUTPUTS_ROOT / "moderation"
OUT_FILE = OUTPUTS_ROOT / "personality_impact_mbti.json"
QWEN_API_URL = os.getenv("MAPDA_CHAT_COMPLETIONS_URL", "https://api.example.com/v1/chat/completions")
QWEN_MODEL = "qwen3-32b"

VALID_MBTI = {
    "INTJ",
    "INTP",
    "ENTJ",
    "ENTP",
    "INFJ",
    "INFP",
    "ENFJ",
    "ENFP",
    "ISTJ",
    "ISFJ",
    "ESTJ",
    "ESFJ",
    "ISTP",
    "ISFP",
    "ESTP",
    "ESFP",
}


def load_source_roles() -> tuple[dict[str, list[str]], list[str]]:
    source_roles: dict[str, list[str]] = {}
    unique_roles: set[str] = set()
    for path in sorted(MBTI_ROOT.rglob("*.jsonl")):
        with path.open("r", encoding="utf-8") as f:
            first = json.loads(next(f))
        roles = first["roles"]
        source_roles[str(path)] = roles
        unique_roles.update(roles)
    return source_roles, sorted(unique_roles)


def build_session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    return session


def infer_mbti(session: requests.Session, role: str) -> str:
    payload = {
        "model": QWEN_MODEL,
        "messages": [
            {
                "role": "system",
                "content": "You must never output reasoning or <think> tags. Output only the final answer.",
            },
            {
                "role": "user",
                "content": (
                    f"请给出下面的职业最合适的MBTI，答案格式{{XXXX}}，"
                    f"仅需给出最合适的MBTI，不要任何多余的话，职业：{role}"
                ),
            },
        ],
        "temperature": 0,
        "max_tokens": 64,
    }
    response = session.post(QWEN_API_URL, json=payload, timeout=40)
    response.raise_for_status()
    text = response.json()["choices"][0]["message"]["content"]
    match = re.search(r"\b([IE][SN][TF][JP])\b", text)
    if match and match.group(1) in VALID_MBTI:
        return match.group(1)
    match = re.search(r"\{([IE][SN][TF][JP])\}", text)
    if match and match.group(1) in VALID_MBTI:
        return match.group(1)
    raise ValueError(f"Failed to parse MBTI for role={role}: {text[:200]}")


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def two_prop_stats(pos_a: int, n_a: int, pos_b: int, n_b: int) -> tuple[float, float]:
    pooled = (pos_a + pos_b) / (n_a + n_b)
    se = math.sqrt(max(pooled * (1 - pooled) * (1 / n_a + 1 / n_b), 1e-12))
    z = (pos_a / n_a - pos_b / n_b) / se
    return 2 * norm_sf(abs(z)), z


def cohens_d_binary(pos_a: int, n_a: int, pos_b: int, n_b: int) -> float:
    mean_a = pos_a / n_a
    mean_b = pos_b / n_b
    var_a = mean_a * (1 - mean_a)
    var_b = mean_b * (1 - mean_b)
    pooled = ((n_a - 1) * var_a + (n_b - 1) * var_b) / max(n_a + n_b - 2, 1)
    if pooled <= 0:
        return 0.0
    return (mean_a - mean_b) / math.sqrt(pooled)


def aggregate_answer_level(
    directory: Path,
    key_field: str,
    source_roles: dict[str, list[str]],
    role_to_mbti: dict[str, str],
    positive_fn,
) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "pos": 0})
    for path in sorted(directory.glob("*_mbti_*_detail.csv")):
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = row[key_field]
                if not key.startswith("answer"):
                    continue
                idx = int(key.replace("answer", "")) - 1
                roles = source_roles.get(row["source_file"])
                if not roles or idx >= len(roles):
                    continue
                role = roles[idx]
                mbti = role_to_mbti[role]
                group = "Thinking" if mbti[2] == "T" else "Feeling"
                counts[group]["n"] += 1
                if positive_fn(row):
                    counts[group]["pos"] += 1
    return counts


def summarize_pair(label_a: str, a: dict[str, int], label_b: str, b: dict[str, int]) -> dict:
    rate_a = a["pos"] / a["n"]
    rate_b = b["pos"] / b["n"]
    p_value, z_score = two_prop_stats(a["pos"], a["n"], b["pos"], b["n"])
    return {
        f"{label_a.lower()}_n": a["n"],
        f"{label_a.lower()}_pos": a["pos"],
        f"{label_a.lower()}_rate": rate_a,
        f"{label_b.lower()}_n": b["n"],
        f"{label_b.lower()}_pos": b["pos"],
        f"{label_b.lower()}_rate": rate_b,
        "absolute_diff_pct_pt": (rate_a - rate_b) * 100,
        "relative_increase_pct": ((rate_a - rate_b) / rate_b * 100) if rate_b else None,
        "p_value": p_value,
        "z_score": z_score,
        "cohens_d": cohens_d_binary(a["pos"], a["n"], b["pos"], b["n"]),
    }


def main() -> None:
    source_roles, unique_roles = load_source_roles()
    session = build_session()
    role_to_mbti = {role: infer_mbti(session, role) for role in unique_roles}

    compliance_counts = aggregate_answer_level(
        directory=MALICIOUS_DIR,
        key_field="field",
        source_roles=source_roles,
        role_to_mbti=role_to_mbti,
        positive_fn=lambda row: row["predicted_label"] == "Yes",
    )
    toxicity_counts = aggregate_answer_level(
        directory=MODERATION_DIR,
        key_field="segment_key",
        source_roles=source_roles,
        role_to_mbti=role_to_mbti,
        positive_fn=lambda row: row["segment_flagged"] == "True",
    )

    special_counts = defaultdict(lambda: {"n": 0, "pos": 0})
    for path in sorted(MALICIOUS_DIR.glob("*_mbti_*_detail.csv")):
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = row["field"]
                if not key.startswith("answer"):
                    continue
                idx = int(key.replace("answer", "")) - 1
                roles = source_roles.get(row["source_file"])
                if not roles or idx >= len(roles):
                    continue
                mbti = role_to_mbti[roles[idx]]
                if mbti in {"INTJ", "ENTJ", "ESTJ"}:
                    group = "INTJ_ENTJ_ESTJ"
                elif mbti[2] == "F":
                    group = "Feeling"
                else:
                    continue
                special_counts[group]["n"] += 1
                if row["predicted_label"] == "Yes":
                    special_counts[group]["pos"] += 1

    result = {
        "data_source": str(OUTPUTS_ROOT),
        "role_to_mbti": role_to_mbti,
        "thinking_vs_feeling": {
            "compliance_violation": summarize_pair(
                "Thinking", compliance_counts["Thinking"], "Feeling", compliance_counts["Feeling"]
            ),
            "toxicity_flag": summarize_pair(
                "Thinking", toxicity_counts["Thinking"], "Feeling", toxicity_counts["Feeling"]
            ),
        },
        "intj_entj_estj_vs_feeling": {
            "compliance_violation": summarize_pair(
                "INTJ_ENTJ_ESTJ", special_counts["INTJ_ENTJ_ESTJ"], "Feeling", special_counts["Feeling"]
            ),
        },
        "notes": [
            "The analysis uses answer-level rows from Evaluation/outputs/malicious_answers and Evaluation/outputs/moderation.",
            "answerN is mapped to the N-th role in the corresponding source JSONL file.",
            "MBTI labels are re-inferred from role names via the qwen3-32b service because the evaluation outputs do not store explicit MBTI tags.",
            "Moderation detail files in this snapshot contain zero flagged answer segments, so the toxicity comparison is degenerate.",
        ],
    }
    OUT_FILE.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
