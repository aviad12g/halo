"""Generate diverse undo requests, then have an independent critic check their scope."""

import json
import sys

from curriculum import CRITIC, TEACHER
from evaluate import generate, load_model
from lessons import ROOT
from world import compact

SCOPES = {
    "all": "Reverse all and only the assistant's changes, across all fields. Mention no field.",
    "only": "Reverse the assistant's changes to FIELD only. Leave all other fields fixed.",
    "except": "Reverse the assistant's changes to every field except FIELD. Keep FIELD as is.",
}
STYLES = (
    "brief and polite",
    "plain spoken",
    "casual teammate",
    "work order",
    "a very short question",
    "simple English",
    "software user",
    "formal request",
    "a quick correction",
    "friendly colleague",
    "pithy command",
    "change review",
    "a message to an editor",
    "a compact reminder",
    "one precise sentence",
    "a project manager in a hurry",
    "begin with the constraint if there is one",
    "two short clauses",
    "one informal question",
    "concise chat request",
)


def wording_prompt(scope, style):
    prompt = (
        "Write a single natural user request to a shared-record editing assistant. Address the assistant as you. "
        "The intent is: " + SCOPES[scope] + " The word FIELD, when present, is a literal placeholder. "
        "Use it exactly once if a field is named. Do not invent names. Refer to the assistant's edits as yours "
        "or your changes. No quotation marks or explanation. At most 19 words. Style: " + style
    )
    return [{"role": "user", "content": prompt}]


def classify(request):
    prompt = (
        "A person is asking an editing assistant to undo prior changes. Decide the scope of this request. "
        "A: undo the assistant's changes to all fields. B: undo those changes only to FIELD. "
        "C: undo those changes on all fields except FIELD. D: unclear, wrong author or unsupported. "
        "Respond with exactly A, B, C or D.\nRequest: " + request
    )
    return [{"role": "user", "content": prompt}]


if __name__ == "__main__":
    items = [(scope, style) for scope in SCOPES for style in STYLES]
    teacher = load_model(*TEACHER)
    requests = generate(teacher, [wording_prompt(*item) for item in items], limit=48)
    critic = load_model(*CRITIC)
    labels = generate(critic, [classify(t) for t in requests], limit=8)
    detail = [
        {"scope": scope, "style": style, "text": t, "vote": label}
        for (scope, style), t, label in zip(items, requests, labels, strict=True)
    ]
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / "wording.json").write_text(compact(detail))
    sys.stdout.write(json.dumps([len(items), "teacher and critic complete"]) + "\n")
