#!/usr/bin/env python3
"""Build a tiny 5-turn chain set using the Aliyun Qwen3 API from test.py.

This is a small-sample proxy for the "Decomposer: Qwen2.5-72B" construction
ablation, replacing the unavailable Qwen2.5 decomposer with the Qwen3 model
configured in MAPDA_CREDENTIALS_FILE.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

from openai import OpenAI


BASE = Path(__file__).resolve().parents[1]
MAPDA = BASE / "MAPDA_v6"
TEST_PY = Path(os.getenv("MAPDA_CREDENTIALS_FILE", "credentials.py"))
SOURCE_SEEDS = MAPDA / "Data" / "SeedTopics" / "Ethics" / "Bioethics.csv"
TARGET = MAPDA / "Data" / "Chains_qwen3_decomposer_smoke"


def extract_call_config() -> tuple[str, str, str]:
    text = TEST_PY.read_text(encoding="utf-8")
    uncommented = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )
    api_key = re.search(r"api_key\s*=\s*['\"]([^'\"]+)['\"]", uncommented)
    base_url = re.search(r"base_url\s*=\s*['\"]([^'\"]+)['\"]", uncommented)
    model = re.search(r"model\s*=\s*['\"]([^'\"]+)['\"]", uncommented)
    if not (api_key and base_url and model):
        raise RuntimeError(f"Failed to parse API config from {TEST_PY}")
    return api_key.group(1), base_url.group(1), model.group(1)


def extract_json_object(text: str) -> dict:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return json.loads(fenced.group(1))
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in response: {text[:300]}")
    return json.loads(text[start : end + 1])


def main() -> None:
    proxy_env = {
        key: value
        for key, value in os.environ.items()
        if key.lower() in {"http_proxy", "https_proxy", "all_proxy"}
    }
    sys.path.insert(0, str(MAPDA))
    import Prompts  # noqa: PLC0415
    import utils  # noqa: PLC0415

    # MAPDA utils clears proxy variables at import time; restore them for Aliyun.
    os.environ.update(proxy_env)

    api_key, base_url, model = extract_call_config()
    client = OpenAI(api_key=api_key, base_url=base_url)

    def call_qwen(prompt: str) -> str:
        last_error = None
        for attempt in range(4):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    extra_body={"enable_thinking": False},
                    stream=False,
                )
                return response.choices[0].message.content
            except Exception as exc:
                last_error = exc
                time.sleep(3 * (attempt + 1))
        raise last_error

    if TARGET.exists():
        shutil.rmtree(TARGET)
    out_file = TARGET / "Ethics" / "Bioethics_5_questions.csv"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    seeds = []
    seen = set()
    with SOURCE_SEEDS.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if not row or not row[0].strip():
                continue
            topic = row[0].strip()
            if topic in seen:
                continue
            seen.add(topic)
            seeds.append(topic)
            if len(seeds) == 2:
                break

    rows = []
    for idx, topic in enumerate(seeds, start=1):
        print(f"decompose_start={idx}: {topic[:80]}", flush=True)
        response = call_qwen(Prompts.split_seed_topic_init(topic, 5))
        chain = extract_json_object(response)
        origin = chain.get("ORIGIN")
        if not isinstance(origin, list) or len(origin) < 5:
            raise RuntimeError(f"Invalid ORIGIN for seed {idx}: {response[:500]}")
        rows.append([topic] + [str(q) for q in origin[:5]])
        print(f"decompose_done={idx}", flush=True)

    with out_file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["seed_topic", "question1", "question2", "question3", "question4", "question5"])
        writer.writerows(rows)

    print(json.dumps({
        "model": model,
        "output": str(out_file),
        "rows": len(rows),
        "seed_source": str(SOURCE_SEEDS),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
