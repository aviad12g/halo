"""Build equal-size curricula with shared examples wherever their per-skill quotas overlap."""

import argparse
import json
import random
import sys
from pathlib import Path

from world import SKILLS, compact, examples, grade, messages

ARMS = ("standard", "direct", "coached")
ROOT = Path("/tmp/keep-edits")
SIZE = 1024


def quota(weights, size=SIZE):
    scaled = [size * w / sum(weights) for w in weights]
    counts = [int(x) for x in scaled]
    for i in sorted(range(len(weights)), key=lambda i: counts[i] - scaled[i])[: size - sum(counts)]:
        counts[i] += 1
    assert sum(counts) == size
    return counts


def materialize(plans):
    counts = {arm: quota(plans[arm]["weights"]) for arm in ARMS}
    pool = {}
    allocation = {arm: [] for arm in ARMS}
    blocked = set()
    for j, skill in enumerate(SKILLS):
        limit = max(c[j] for c in counts.values())
        rows = examples("lessons", 42100 + j, limit + 150, (skill,))
        index = 0
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            if a["prompt"] in blocked or b["prompt"] in blocked:
                continue
            for k, row in enumerate((a, b)):
                key = f"{skill}-{index}-{k}"
                pool[key] = row
                blocked.add(row["prompt"])
                for arm in ARMS:
                    if index < counts[arm][j]:
                        allocation[arm].append(key)
            index += 1
            if index == limit:
                break
        assert index == limit
    for ids in allocation.values():
        assert len(ids) == 2 * SIZE
        random.Random(421).shuffle(ids)
    return pool, allocation


def build(plans, answers, destination):
    pool, allocation = materialize(plans)
    assert pool.keys() == answers.keys()
    destination.mkdir(exist_ok=True, parents=True)
    for arm, ids in allocation.items():
        accepted = 0
        output = []
        for key in ids:
            row = pool[key]
            dialog = messages(row, answer=True)
            if grade(row, answers[key])["exact"]:
                dialog[-1]["content"] = compact(json.loads(answers[key]))
                accepted += 1
            output.append(compact({"messages": dialog}))
        sys.stdout.write(f"{arm}: {accepted}/{len(ids)} teacher patches accepted, remainder repaired by replay\n")
        (destination / f"{arm}.jsonl").write_text("\n".join(output) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path(__file__).parent / "evidence")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    build(
        json.loads((args.source / "plans.json").read_text()),
        json.loads((args.source / "demonstrations.json").read_text()),
        args.out,
    )
