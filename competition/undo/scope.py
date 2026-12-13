"""Keep the history intact and mark literal mentions of the selected field in the request."""

import argparse
import json
import random
import re

from field_actions import LETTERS, choices
from focus import SOURCE, curricula
from lessons import ROOT
from world import compact, examples, grade

ARMS = ("fixed", "draft", "revised")
SEEDS = (11801, 12721, 13807)
RULE = (
    "You are the editor called You. A bracketed name in the request refers to the selected field. "
    "Honor the user's scope. Undo only your assignments, preserving other editors' writes. "
    "The log runs from oldest to newest. Choose A if nothing needs changing. Answer with one letter."
)


def prompt(row, field):
    request = row["prompt"].rsplit("\n", 1)[-1]
    request = re.sub(r"(?<!\w)" + re.escape(field) + r"(?!\w)", lambda _: f"[{field}]", request)
    options = choices(row, field)
    lines = [f"Field [{field}]", f"Initial value: {row['start'][field]}"]
    lines.extend(f"{author} wrote {value}" for author, key, value in row["edits"] if key == field)
    lines.extend([f"Request: {request}", "A leave unchanged"])
    lines.extend(f"{LETTERS[i]} restore {v}" for i, v in enumerate(options[1:], 1))
    lines.append(f"Action for [{field}]?")
    return [{"role": "system", "content": RULE}, {"role": "user", "content": "\n".join(lines)}]


def templates(arm):
    if arm == "fixed":
        return {}
    if arm == "draft":
        rows = json.loads((SOURCE / "wording.json").read_text())
    else:
        rows = json.loads((SOURCE / "wording-revised.json").read_text())["proposals"]
    approved = json.loads((SOURCE / "approved.json").read_text())[arm]
    selected = {"all": [], "only": [], "except": []}
    for i in approved:
        item = rows[i]
        text, scope = item["text"], item["scope"]
        assert item["vote"] == {"all": "A", "only": "B", "except": "C"}[scope]
        assert text.count("FIELD") == int(scope != "all")
        assert text not in selected[scope] and "\n" not in text
        selected[scope].append(text)
    assert all(selected.values())
    return selected


def rephrase(row, bank, rng):
    # Only the training generator sees the scope label. All evaluation requests come from new schemas.
    if not bank or rng.random() < 0.5:
        return row
    excluded = set(row["current"]) - set(row["remove"])
    if not excluded:
        request = rng.choice(bank["all"])
    elif len(excluded) == 1:
        request = rng.choice(bank["except"]).replace("FIELD", excluded.pop())
    else:
        request = rng.choice(bank["only"]).replace("FIELD", row["remove"][0])
    return row | {"prompt": row["prompt"].rsplit("\n", 1)[0] + "\n" + request}


def training_rows(arm):
    bank = templates(arm)
    pool, allocation = curricula()
    first = json.loads((SOURCE / "demonstrations.json").read_text())
    second = json.loads((SOURCE / "revisions.json").read_text())["updates"]
    for key in allocation["bounded"]:
        record = pool[key]
        row = rephrase(record, bank, random.Random(f"scope:{key}"))
        patch = record["patch"]
        for answers in (first, second):
            if key in answers and grade(record, answers[key])["exact"]:
                patch = json.loads(answers[key])
                break
        for field in sorted(row["current"]):
            answer = LETTERS[choices(row, field).index(patch.get(field))]
            yield {"messages": prompt(row, field) + [{"role": "assistant", "content": answer}]}


def review(seed):
    return examples("review", seed, 96)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "train.jsonl").open("w") as out:
        for example in training_rows(args.arm):
            out.write(compact(example) + "\n")
