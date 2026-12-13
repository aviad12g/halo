"""Hold predictions fixed. Replace a group of answers with known labels only for error analysis."""

import argparse
import json
import sys
from pathlib import Path

from split_decisions import SEEDS, assemble, reserve, supervision
from stress import SEEDS as LONG_SEEDS
from stress import challenge
from world import score


def explain(rows, recorded):
    reference = [v for row in rows for v in supervision(row, row["patch"])]
    stride = 1 + len(rows[0]["current"])
    assert len(recorded) == len(reference)
    scope = [i % stride == 0 for i in range(len(recorded))]

    def take(condition):
        return [r if yes == condition else g for r, g, yes in zip(recorded, reference, scope, strict=True)]

    return {
        "scope_correct": sum(r == g for r, g in zip(recorded[::stride], reference[::stride], strict=True)),
        "history_correct": sum(r == g and not s for r, g, s in zip(recorded, reference, scope, strict=True)),
        "actual": score(rows, assemble(rows, recorded)),
        "given_scope": score(rows, assemble(rows, take(False))),
        "given_histories": score(rows, assemble(rows, take(True))),
    }


def check(path, seeds, method):
    rows, labels, patches = [], [], []
    for seed in seeds:
        batch = method(seed)
        actual = json.loads((path / f"{seed}.json").read_text())
        patches.extend(actual)
        rows.extend(batch)
        f = path / f"actions-{seed}.json"
        if f.exists():
            labels.extend(json.loads(f.read_text()))
    if not labels:
        return {"actual": score(rows, patches)}
    assert assemble(rows, labels) == patches
    return explain(rows, labels)


def report(root):
    return {
        "reserve": {arm: check(root / "split" / arm, SEEDS, reserve) for arm in ("base", "original", "bounded-421")},
        "stress": {arm: check(root / "stress" / arm, LONG_SEEDS, challenge) for arm in ("base", "original", "new")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).parent / "evidence")
    sys.stdout.write(json.dumps(report(parser.parse_args().root), indent=2) + "\n")
