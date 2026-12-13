"""An independent assistant comments on the teacher's wording and checks the revised requests."""

import json
import sys

from curriculum import CRITIC, TEACHER, consult
from evaluate import generate, load_model
from focus import SOURCE
from lessons import ROOT
from wording import SCOPES, STYLES, classify
from world import compact

VERBS = ("undo", "revert", "roll back", "cancel", "discard", "remove", "take back", "back out", "unwind", "retract")


def revise(scope, style, verb, note):
    question = (
        "You write short requests for an editing assistant. Here is the review of your first batch:\n"
        + note
        + "\nWrite ONE new example addressed to the assistant. Intended meaning: "
        + SCOPES[scope]
        + f" Use the verb '{verb}'. Style: {style}. "
        "Specify that these are the assistant's own changes using 'your' or 'you made'. "
        "Refer to a named field with FIELD exactly once, or zero times if none is named. "
        "No explanation. No extra examples. No quotes."
    )
    return [{"role": "user", "content": question}]


if __name__ == "__main__":
    critic = load_model(*CRITIC)
    first = json.loads((SOURCE / "wording.json").read_text())
    prompt = (
        "Review these draft requests written by a teacher training an editing assistant. "
        "A means undo all of the assistant's edits, B only FIELD, C all except FIELD. D means ambiguous. "
        "Write the teacher one short note on repetitive language, scope ambiguity or author confusion. "
        "Point to one actual error. Give concrete advice in 80 words, with no new examples.\n"
        + "\n".join(f"{r['scope']} / {r['vote']}: {r['text']}" for r in first)
    )
    note = consult(critic, prompt, limit=180)
    teacher = load_model(*TEACHER)
    items = [(s, style, VERBS[i % len(VERBS)]) for s in SCOPES for i, style in enumerate(STYLES)]
    requests = generate(teacher, [revise(*item, note) for item in items], limit=56)
    labels = generate(critic, [classify(t) for t in requests], limit=8)
    detail = [
        {"scope": scope, "style": style, "verb": verb, "text": t, "vote": label}
        for (scope, style, verb), t, label in zip(items, requests, labels, strict=True)
    ]
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / "wording-revised.json").write_text(compact({"note": note, "proposals": detail}))
    sys.stdout.write(note + "\n")
