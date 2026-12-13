"""Optional offline review rule. Compare a proposed edit with replay under the model's own predicted scope."""

import argparse
import json
import sys
from pathlib import Path

from split_decisions import SEEDS, assemble, mention, reserve
from stress import SEEDS as HARD_SEEDS
from stress import challenge
from world import compact, grade, replay, score


def proposed_action(row, scope):
    fields = set(row["current"])
    named = set(mention(row))
    allowed = (fields, named, fields - named)[scope]
    target = replay(row["start"], row["edits"], allowed)
    return compact({k: v for k, v in target.items() if row["current"][k] != v})


def evaluate(folder, seeds, sample):
    rows, predictions, proposals = [], [], []
    for seed in seeds:
        batch = sample(seed)
        visible = [{k: r[k] for k in ("current", "start", "edits", "prompt")} for r in batch]
        labels = json.loads((folder / f"actions-{seed}.json").read_text())
        answers = json.loads((folder / f"{seed}.json").read_text())
        assert answers == assemble(visible, labels)
        stride = 1 + len(visible[0]["current"])
        for item, scope in zip(visible, labels[::stride], strict=True):
            proposals.append(proposed_action(item, scope))
        rows.extend(batch)
        predictions.extend(answers)
    # The rule uses no labels. The following grades are computed only after the accept/refer decision.
    accepted = [a == b for a, b in zip(predictions, proposals, strict=True)]
    grades = [grade(row, pred) for row, pred in zip(rows, predictions, strict=True)]
    agreed = [g for a, g in zip(accepted, grades, strict=True) if a]
    return {
        "cases": len(rows),
        "accepted": sum(accepted),
        "referred": len(rows) - sum(accepted),
        "accepted_exact": sum(g["exact"] for g in agreed),
        "accepted_damage": sum(g["collateral"] for g in agreed),
        "scope_with_replay": score(rows, proposals),
    }


def report(root):
    return {
        "reserve": {k: evaluate(root / "split" / k, SEEDS, reserve) for k in ("base", "bounded-421")},
        "stress": {k: evaluate(root / "stress" / k, HARD_SEEDS, challenge) for k in ("base", "new")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).parent / "evidence")
    sys.stdout.write(json.dumps(report(parser.parse_args().root), indent=2) + "\n")
