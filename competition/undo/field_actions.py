"""Select a reversible action for each field from the public log. All prior assignments are candidates."""

import argparse
import json
from pathlib import Path

from lessons import ARMS, ROOT, materialize
from world import compact, examples

LETTERS = "ABCDEFGH"
INSTRUCTIONS = (
    "You are the editor called You. Act on the selected field only. Follow the user's undo scope. "
    "Preserve other editors' work. If an undo applies, use the most recent surviving assignment or the "
    "original value. Pick the letter for the minimal update. Choose A when the field should stay as it is. "
    "Answer with one letter."
)


def choices(row, field):
    # Offer every historical value except the current one. No access to the target or undo scope.
    history = [row["start"][field]] + [v for _, k, v in row["edits"] if k == field]
    prior = list(dict.fromkeys(v for v in history if v != history[-1]))
    return [None, *prior]


def question(row, field):
    options = choices(row, field)
    actions = ["A leave unchanged"] + [f"{LETTERS[i]} set to {v}" for i, v in enumerate(options[1:], 1)]
    menu = " | ".join(actions)
    prompt = f"{row['prompt']}\nSelected field: {field}\nActions: {menu}\nWhich action?"
    return [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": prompt}]


def teacher_example(row, field, patch):
    target = LETTERS[choices(row, field).index(patch.get(field))]
    return {"messages": [*question(row, field), {"role": "assistant", "content": target}]}


def decisions(records, labels):
    outputs = []
    it = iter(labels)
    for r in records:
        patch = {}
        for field in sorted(r["current"]):
            value = choices(r, field)[next(it)]
            if value is not None:
                patch[field] = value
        outputs.append(compact(patch))
    assert next(it, None) is None
    return outputs


def write_fields(arm, source, folder):
    plans = json.loads((source / "plans.json").read_text())
    pool, alloc = materialize(plans)
    answers = [json.loads(line)["messages"] for line in (folder / f"{arm}.jsonl").read_text().splitlines()]
    output = []
    for key, dialog in zip(alloc[arm], answers, strict=True):
        row = pool[key]
        assert row["prompt"] == dialog[1]["content"]
        patch = json.loads(dialog[-1]["content"])
        for field in sorted(row["current"]):
            output.append(compact(teacher_example(row, field, patch)))
    (folder / f"{arm}-fields.jsonl").write_text("\n".join(output) + "\n")


def probe():
    return examples("probe", 1301, 36)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path(__file__).parent / "evidence")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    for name in ARMS:
        write_fields(name, args.source, args.out)
