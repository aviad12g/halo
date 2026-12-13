"""Ask which fields the user means independently of what value would survive an undo."""

import argparse
import json
import random
import re

from field_actions import LETTERS, choices, decisions
from focus import SOURCE, curricula
from lessons import ROOT
from scope import rephrase, templates
from world import compact, examples, grade, replay

SEEDS = (14923, 15551, 16217)
PLANS = ("direct", "bounded")
# Follow-up comparisons after the first results. The submitted checkpoint remains bounded, seed 421.
CONTROLS = {
    "mixdraft": ("bounded", "draft"),
    "directrevised": ("direct", "revised"),
    "directfixed": ("direct", "fixed"),
    "mixfixed": ("bounded", "fixed"),
}
SETTINGS = {"direct": ("direct", "draft"), "bounded": ("bounded", "revised"), **CONTROLS}


def reserve(seed):
    return examples("reserve", seed, 96)


def dialog(rule, text):
    return [{"role": "system", "content": rule}, {"role": "user", "content": text}]


def mention(row):
    """Fields literally mentioned in the visible request, without classifying its intent."""
    request = row["prompt"].rsplit("\n", 1)[-1]
    return [name for name in sorted(row["current"]) if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", request)]


def scope_question(row):
    request = row["prompt"].rsplit("\n", 1)[-1]
    fields = ", ".join(sorted(row["current"]))
    named = ", ".join(mention(row)) or "none"
    return dialog(
        "Choose the scope of the undo request. Respond with one letter.",
        f"Fields: {fields}\nRequest: {request}\nNamed: {named}\nA all fields\nB only named fields\n"
        "C all except named fields\nScope?",
    )


def history_question(row, field):
    options = choices(row, field)

    def tag(value):
        return LETTERS[options.index(value)] if value in options else "A"

    initial = row["start"][field]
    lines = [f"Field: {field}", f"Initial: {initial} ({tag(initial)})"]
    lines.extend(f"{a} wrote {v} ({tag(v)})" for a, k, v in row["edits"] if k == field)
    lines.append("A keep current value")
    lines.extend(f"{LETTERS[i]} restore {v}" for i, v in enumerate(options[1:], 1))
    lines.append("Action?")
    return dialog(
        "Undo all writes by You to this field. Keep other editors' work. "
        "The history runs from oldest to newest. Reply with the letter of the surviving value.",
        "\n".join(lines),
    )


def queries(rows):
    for row in rows:
        yield scope_question(row), 3
        for field in sorted(row["current"]):
            yield history_question(row, field), len(choices(row, field))


def assemble(rows, predictions):
    it = iter(predictions)
    labels = []
    for row in rows:
        selected = next(it)
        named = set(mention(row))
        for field in sorted(row["current"]):
            label = next(it)
            include = (True, field in named, field not in named)[selected]
            labels.append(label if include else 0)
    assert next(it, None) is None
    return decisions(rows, labels)


def supervision(row, patch):
    """Replay an unrestricted undo only for fields outside the teacher's requested patch."""
    fields = set(row["current"])
    selected = set(row["remove"])
    named = set(mention(row))
    selection = 0 if selected == fields else 1 if selected == named else 2
    assert (fields, named, fields - named)[selection] == selected
    yield selection
    unrestricted = replay(row["start"], row["edits"], fields)
    for field in sorted(fields):
        value = unrestricted[field] if field not in selected else patch.get(field, row["current"][field])
        assert unrestricted[field] == value
        yield choices(row, field).index(value if value != row["current"][field] else None)


def training_rows(arm):
    pool, allocation = curricula()
    allocation_name, wording = SETTINGS[arm]
    bank = templates(wording)
    first = json.loads((SOURCE / "demonstrations.json").read_text())
    second = json.loads((SOURCE / "revisions.json").read_text())["updates"]
    for key in allocation[allocation_name]:
        row = rephrase(pool[key], bank, random.Random(f"scope:{key}"))
        patch = row["patch"]
        for answers in (first, second):
            if key in answers and grade(row, answers[key])["exact"]:
                patch = json.loads(answers[key])
                break
        labels = list(supervision(row, patch))
        assert assemble([row], labels) == [compact(patch)]
        for (messages, size), label in zip(queries([row]), labels, strict=True):
            assert label < size
            yield {"messages": messages + [{"role": "assistant", "content": LETTERS[label]}]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=tuple(SETTINGS))
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "train.jsonl").open("w") as out:
        for example in training_rows(args.arm):
            out.write(compact(example) + "\n")
