"""Compare separately loaded models with a common, constant prompt and model-independent scoring."""

import argparse
import json
import sys
from pathlib import Path

from extended import SEEDS, fresh
from split_decisions import SEEDS as SHORT
from split_decisions import assemble, queries, reserve
from stress import SEEDS as LONG
from stress import challenge
from transfer_audit import ADAPTER, REVISION, read
from verify_edits import proposed_action
from world import compact, score


def suites(ranges=None):
    for seed in SEEDS:
        yield f"fresh-{seed}", fresh(seed)
    for seed in SHORT:
        yield f"short-{seed}", reserve(seed)
    for seed in LONG:
        yield f"long-{seed}", challenge(seed)
    if ranges:
        yield "versions", read(ranges)[0]


def evaluate(folder, model=None, ranges=None):
    if model:
        from evaluate import load_model  # noqa: PLC0415
        from huggingface_hub import snapshot_download  # noqa: PLC0415
        from select_actions import classify_actions  # noqa: PLC0415

        if model == ADAPTER:
            model = snapshot_download(
                ADAPTER, revision=REVISION, allow_patterns=["adapter_config.json", "adapter_model.safetensors"]
            )
        folder.mkdir(exist_ok=False, parents=True)
        engine = load_model(adapter=None if model == "base" else model)
    result = {}
    for name, rows in suites(ranges):
        inputs = [{k: r[k] for k in ("start", "current", "edits", "prompt")} for r in rows]
        path = folder / (name + ".json")
        if model:
            labels = classify_actions(engine, list(queries(inputs)), 32)
            path.write_text(compact(labels) + "\n")
        labels = json.loads(path.read_text())
        assert all(0 <= a < n for a, (_, n) in zip(labels, queries(inputs), strict=True))
        output = assemble(inputs, labels)
        stride = len(inputs[0]["start"]) + 1
        replay = [proposed_action(r, k) for r, k in zip(inputs, labels[::stride], strict=True)]
        result[name] = {"split": score(rows, output), "scope_with_replay": score(rows, replay)}
        sys.stdout.write(f"{name} {compact(result[name])}\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", help="base, Hub ID or adapter path. Omit to grade saved letters on CPU.")
    parser.add_argument("--ranges", type=Path)
    args = parser.parse_args()
    evaluate(args.folder, args.model, args.ranges)
