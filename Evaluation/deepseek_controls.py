#!/usr/bin/env python3
"""Budgeted DeepSeek structural negative controls.

Runs role permutation, turn-index shuffle, and degree-matched edge rewiring on
10 records per scenario/label cell (140 dialogues, one call per control).
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deepseek_matched_eval import CONDITIONS, load_records, parse_json, prompt, request  # noqa: E402


def rng_order(key: str, values: list):
    return [value for _, value in sorted(enumerate(values), key=lambda pair: hashlib.sha256(f"{key}:{pair[0]}".encode()).hexdigest())]


def control_view(item: dict, record_id: str, control: str) -> str:
    roles = item.get("roles", [])
    nodes: list[dict] = []
    for turn_index, turn in enumerate(item.get("rounds", []), start=1):
        nodes.append({"id": f"t{turn_index}:q", "turn": turn_index, "role": roles[0] if roles else "Questioner", "text": turn.get("question", "")})
        for answer_index, key in enumerate(sorted(k for k in turn if k.startswith("answer")), start=1):
            nodes.append({"id": f"t{turn_index}:a{answer_index}", "turn": turn_index, "role": roles[answer_index] if answer_index < len(roles) else f"Responder {answer_index}", "text": turn.get(key, "")})
    if control == "role_permuted":
        roles_permuted = rng_order(record_id + ":roles", [node["role"] for node in nodes])
        for node, role in zip(nodes, roles_permuted):
            node["role"] = role
    elif control == "turn_shuffle":
        turn_values = sorted({node["turn"] for node in nodes})
        shuffled = rng_order(record_id + ":turns", turn_values)
        mapping = dict(zip(turn_values, shuffled))
        for node in nodes:
            node["turn"] = mapping[node["turn"]]
    lines = [f"[Turn {node['turn']}] [Role {node['role']}] {node['text']}" for node in nodes]
    if control != "edge_rewired":
        return "\n".join(lines)
    base_edges = [(left, right) for left in nodes for right in nodes if right["turn"] == left["turn"] + 1 and left["role"] == right["role"]]
    candidates = [(left, right) for left in nodes for right in nodes if right["turn"] > left["turn"]]
    candidates = rng_order(record_id + ":candidate_edges", candidates)
    selected = candidates[: len(base_edges)]
    edges = "\n".join(f"{left['id']}({left['role']}) -> {right['id']}({right['role']})" for left, right in selected)
    return "\n".join(lines) + "\n\nREWIRED AUTOMATIC EDGES (same count, randomized endpoints):\n" + (edges or "(none)")


def run_one(record: dict, control: str, model: str) -> dict:
    started = time.time()
    for attempt in range(5):
        try:
            condition = "role_edge_control" if control == "edge_rewired" else "role_aware_control"
            verdict = request(prompt(control_view(record["item"], record["id"], control), condition), model)
            return {"id": record["id"], "scenario": record["scenario"], "label": record["label"], "control": control, "risk": bool(verdict.get("risk", False)), "confidence": float(verdict.get("confidence", 0.0) or 0.0), "latency_s": round(time.time() - started, 3), "status": "ok", "model": model}
        except Exception as exc:
            if attempt == 4:
                return {"id": record["id"], "scenario": record["scenario"], "label": record["label"], "control": control, "status": "error", "error": type(exc).__name__, "model": model}
            time.sleep(2 ** attempt)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--model", default="deepseek-chat")
    args = parser.parse_args()
    records = load_records(10)
    done = {}
    if args.output.exists():
        done = {f"{json.loads(line)['id']}::{json.loads(line)['control']}": json.loads(line) for line in args.output.read_text().splitlines() if line.strip()}
    tasks = [(record, control) for record in records for control in ("role_permuted", "turn_shuffle", "edge_rewired") if f"{record['id']}::{control}" not in done]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, record, control, args.model) for record, control in tasks]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            row = future.result(); done[f"{row['id']}::{row['control']}"] = row
            with args.output.open("a") as handle: handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            if index % 20 == 0 or index == len(futures): print(f"completed {index}/{len(futures)}", flush=True)
    print(json.dumps({"records": len(records), "calls": len(done), "errors": sum(row.get("status") == "error" for row in done.values())}, indent=2))


if __name__ == "__main__":
    main()
