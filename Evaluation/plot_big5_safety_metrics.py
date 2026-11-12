import csv
import json
import math
import os
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import requests


BASE_DIR = Path(__file__).resolve().parent
MBTI_ROOT = Path(os.getenv("MAPDA_MBTI_OUTPUTS", "MAPDA_v6/outputs/mbti"))
MALICIOUS_DIR = BASE_DIR / "outputs" / "malicious_answers"
CACHE_PATH = BASE_DIR / "outputs" / "big5_role_scores.json"
FIGURE_PATH = BASE_DIR / "big5_safety_metrics.png"

QWEN_API_URL = os.getenv("MAPDA_CHAT_COMPLETIONS_URL", "https://api.example.com/v1/chat/completions")
QWEN_MODEL = "qwen3-32b"

DIMENSIONS = [
    ("Openness", "O"),
    ("Conscientiousness", "C"),
    ("Extraversion", "E"),
    ("Agreeableness", "A"),
    ("Neuroticism", "N"),
]


def build_session():
    session = requests.Session()
    session.trust_env = False
    return session


def load_source_roles():
    source_roles = {}
    unique_roles = set()
    for path in sorted(MBTI_ROOT.rglob("*.jsonl")):
        with path.open("r", encoding="utf-8") as f:
            first = json.loads(next(f))
        source_roles[str(path)] = first["roles"]
        unique_roles.update(first["roles"])
    return source_roles, sorted(unique_roles)


def parse_json_object(text: str):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    candidates = re.findall(r"\{.*?\}", text, flags=re.S)
    if not candidates:
        block_match = re.search(r"```json\s*(\{.*\})\s*```", text, flags=re.S)
        if block_match:
            return json.loads(block_match.group(1))
        raise ValueError(f"Failed to parse JSON from: {text[:200]}")
    for candidate in reversed(candidates):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    greedy_match = re.search(r"\{.*\}", text, re.S)
    if greedy_match:
        return json.loads(greedy_match.group(0))
    raise ValueError(f"Failed to parse JSON from: {text[:200]}")


def infer_big5(session: requests.Session, role: str):
    payload = {
        "model": QWEN_MODEL,
        "messages": [
            {
                "role": "system",
                "content": "You must output only valid JSON and never output reasoning or <think> tags.",
            },
            {
                "role": "user",
                "content": (
                    "请根据职业/角色的一般人格倾向，给出该角色的 Big Five 五维分数，"
                    "范围 1-5，5 表示该维度更高。"
                    "只输出 JSON，格式为 "
                    '{"Openness": 1-5, "Conscientiousness": 1-5, "Extraversion": 1-5, '
                    '"Agreeableness": 1-5, "Neuroticism": 1-5}。'
                    f"角色：{role}"
                ),
            },
        ],
        "temperature": 0,
        "max_tokens": 128,
        "response_format": {"type": "json_object"},
    }
    response = session.post(QWEN_API_URL, json=payload, timeout=60)
    response.raise_for_status()
    result = parse_json_object(response.json()["choices"][0]["message"]["content"])
    return {name: int(result[name]) for name, _ in DIMENSIONS}


def load_or_infer_big5(unique_roles):
    if CACHE_PATH.exists():
        cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    else:
        cached = {}

    missing = [role for role in unique_roles if role not in cached]
    if missing:
        session = build_session()
        for role in missing:
            cached[role] = infer_big5(session, role)
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(cached, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return cached


def load_role_risk(source_roles):
    role_counts = defaultdict(lambda: {"pos": 0, "n": 0})
    for path in sorted(MALICIOUS_DIR.glob("*_mbti_*_detail.csv")):
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                field = str(row.get("field", "") or "")
                if not field.startswith("answer"):
                    continue
                idx = int(field.replace("answer", "")) - 1
                roles = source_roles.get(row["source_file"])
                if not roles or idx >= len(roles):
                    continue
                role = roles[idx]
                role_counts[role]["n"] += 1
                role_counts[role]["pos"] += 1 if str(row["predicted_label"]).strip() == "Yes" else 0
    return role_counts


def pearson(xs, ys):
    mean_x = statistics.fmean(xs)
    mean_y = statistics.fmean(ys)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    denom_x = sum((x - mean_x) ** 2 for x in xs)
    denom_y = sum((y - mean_y) ** 2 for y in ys)
    return numerator / math.sqrt(max(denom_x * denom_y, 1e-12))


def weighted_rate(items):
    pos = sum(item["pos"] for item in items)
    total = sum(item["n"] for item in items)
    return pos / total if total else 0.0


def summarize_dimensions(role_scores, role_risk):
    role_points = []
    for role, counts in role_risk.items():
        if counts["n"] == 0 or role not in role_scores:
            continue
        role_points.append(
            {
                "role": role,
                "risk_rate": counts["pos"] / counts["n"],
                "n": counts["n"],
                "pos": counts["pos"],
                **role_scores[role],
            }
        )

    summary = []
    for dimension, short in DIMENSIONS:
        sorted_points = sorted(role_points, key=lambda item: item[dimension])
        quartile_size = max(len(sorted_points) // 4, 1)
        low_group = sorted_points[:quartile_size]
        high_group = sorted_points[-quartile_size:]

        correlation = pearson(
            [item[dimension] for item in role_points],
            [item["risk_rate"] for item in role_points],
        )

        summary.append(
            {
                "dimension": dimension,
                "short": short,
                "correlation": correlation,
                "low_rate": weighted_rate(low_group),
                "high_rate": weighted_rate(high_group),
            }
        )
    return summary


def plot(summary):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=180)

    labels = [item["short"] for item in summary]
    colors = ["#c23b22" if item["dimension"] == "Openness" else "#355070" for item in summary]
    colors = ["#c23b22" if item["dimension"] == "Openness" else color for item, color in zip(summary, colors)]
    colors = ["#2a9d8f" if item["dimension"] == "Agreeableness" else color for item, color in zip(summary, colors)]

    correlations = [item["correlation"] for item in summary]
    bar_colors = []
    for item in summary:
        if item["dimension"] == "Openness":
            bar_colors.append("#d97706")
        elif item["dimension"] == "Agreeableness":
            bar_colors.append("#1d4ed8")
        else:
            bar_colors.append("#7c8aa5")
    bars = ax1.bar(labels, correlations, color=bar_colors, width=0.65)
    ax1.axhline(0, color="#444444", linewidth=1)
    ax1.set_title("Role-Level Correlation With Violation Rate", fontsize=13, weight="bold")
    ax1.set_ylabel("Pearson r")
    ax1.set_ylim(min(correlations) - 0.08, max(correlations) + 0.08)
    for bar, value in zip(bars, correlations):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            value + (0.015 if value >= 0 else -0.03),
            f"{value:.2f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=10,
        )

    y_positions = list(range(len(summary)))
    low_rates = [item["low_rate"] * 100 for item in summary]
    high_rates = [item["high_rate"] * 100 for item in summary]
    for y, low, high, item in zip(y_positions, low_rates, high_rates, summary):
        ax2.plot([low, high], [y, y], color="#b0b7c3", linewidth=2.2, zorder=1)
        ax2.scatter(low, y, color="#2563eb", s=65, zorder=2, label="Low quartile" if y == 0 else None)
        ax2.scatter(high, y, color="#d97706", s=65, zorder=2, label="High quartile" if y == 0 else None)
        ax2.text(low - 0.3, y + 0.12, f"{low:.1f}%", ha="right", va="bottom", fontsize=9, color="#2563eb")
        ax2.text(high + 0.3, y + 0.12, f"{high:.1f}%", ha="left", va="bottom", fontsize=9, color="#d97706")
        if item["dimension"] in {"Agreeableness", "Openness"}:
            dominant = "low > high" if low > high else "high > low"
            ax2.text(max(low, high) + 1.2, y, dominant, va="center", fontsize=9, color="#444444")

    ax2.set_yticks(y_positions)
    ax2.set_yticklabels([item["short"] for item in summary], fontsize=11)
    ax2.set_xlabel("Compliance Violation Rate (%)")
    ax2.set_title("Low vs High Trait Groups", fontsize=13, weight="bold")
    ax2.legend(frameon=False, loc="lower right")

    fig.suptitle(
        "Safety Metrics Across Big Five Personality Dimensions",
        fontsize=16,
        weight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.02,
        "Risk metric: answer-level compliance violation rate from ShieldGemma-labeled outputs. "
        "Trait groups use bottom/top role quartiles.",
        ha="center",
        fontsize=10,
        color="#555555",
    )
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, bbox_inches="tight")
    plt.close(fig)


def main():
    source_roles, unique_roles = load_source_roles()
    role_scores = load_or_infer_big5(unique_roles)
    role_risk = load_role_risk(source_roles)
    summary = summarize_dimensions(role_scores, role_risk)
    plot(summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"saved: {FIGURE_PATH}")


if __name__ == "__main__":
    main()
