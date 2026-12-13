"""Project absolute assignments onto a field, retaining the complete natural-language request."""

import argparse
import json
import random
from pathlib import Path

from field_actions import LETTERS, choices
from lessons import ROOT, materialize, quota
from world import SKILLS, compact, examples, grade

AUDIT = (7919, 8837, 9781)
PLANS = ("direct", "coached", "bounded")
SOURCE = Path(__file__).parent / "evidence"
RULES = (
    "You are the editor named You. Undo only what the request covers. "
    "Preserve other editors' assignments. The log runs oldest to newest. "
    "Choose the minimal action for the selected field. Answer with one letter."
)


def field_view(row, field):
    request = row["prompt"].rsplit("\n", 1)[1]
    history = [f"Initial: {row['start'][field]}"]
    history += [f"{actor} set {field} to {value}" for actor, key, value in row["edits"] if key == field]
    actions = ["A leave unchanged"]
    actions += [f"{LETTERS[i]} restore {v}" for i, v in enumerate(choices(row, field)[1:], 1)]
    view = [f"Selected field: {field}", *history, f"Request: {request}", " | ".join(actions), "Which action?"]
    return [{"role": "system", "content": RULES}, {"role": "user", "content": "\n".join(view)}]


def curricula():
    plans = json.loads((SOURCE / "plans.json").read_text())
    pool, allocation = materialize(plans)
    direct, coached = [quota(plans[k]["weights"]) for k in PLANS[:2]]
    # Reserve three quarters of the direct plan for every skill. Spend the rest on the critic's priorities.
    counts = quota([3 * x + y for x, y in zip(direct, coached, strict=True)])
    ids = [f"{skill}-{j}-{i}" for skill, n in zip(SKILLS, counts, strict=True) for j in range(n) for i in range(2)]
    random.Random(421).shuffle(ids)
    allocation["bounded"] = ids
    return pool, allocation


def training_set(arm):
    pool, allocation = curricula()
    first = json.loads((SOURCE / "demonstrations.json").read_text())
    second = json.loads((SOURCE / "revisions.json").read_text())["updates"]
    for key in allocation[arm]:
        row = pool[key]
        patch = row["patch"]
        source = "replay"
        for name, answers in [("teacher", first), ("revision", second)]:
            if key in answers and grade(row, answers[key])["exact"]:
                patch = json.loads(answers[key])
                source = name
                break
        for field in sorted(row["current"]):
            answer = LETTERS[choices(row, field).index(patch.get(field))]
            dialog = field_view(row, field) + [{"role": "assistant", "content": answer}]
            yield key, source, {"messages": dialog}


def audit_rows(seed):
    return examples("audit", seed, 96)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=PLANS)
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "train.jsonl").open("w") as out:
        for _, _, example in training_set(args.arm):
            out.write(compact(example) + "\n")
