"""Critique failed training demonstrations and let the teacher use privileged replay state on a second attempt."""

import json
import sys
from pathlib import Path

from curriculum import CRITIC, TEACHER, consult
from evaluate import generate, load_model
from lessons import ROOT, materialize
from world import SKILLS, compact, grade, replay

SOURCE = Path(__file__).parent / "evidence"


def revise():
    plans = json.loads((SOURCE / "plans.json").read_text())
    candidates = json.loads((SOURCE / "demonstrations.json").read_text())
    pool, _ = materialize(plans)
    failed = [k for k, r in pool.items() if not grade(r, candidates[k])["exact"]]
    critic = load_model(*CRITIC)
    audit = "Your prior note to the teacher was: " + plans["note"] + "\n"
    for skill in SKILLS:
        key = next(k for k in failed if k.startswith(skill + "-"))
        row = pool[key]
        audit += (
            row["prompt"]
            + "\nTeacher attempt: "
            + candidates[key]
            + "\nCorrect patch: "
            + compact(row["patch"])
            + "\n"
        )
    note = consult(
        critic,
        audit
        + "\nGive the teacher one brief instruction of at most 60 words to fix its own patch errors. The teacher can now see the correct final record. Explain how to derive the minimal JSON patch from the current and final record. No introductory text.",
    )
    sys.stdout.write(f"Reviewer: {note}\n")
    teacher = load_model(*TEACHER)
    revisions = {}
    for offset in range(0, len(failed), 256):
        group = failed[offset : offset + 256]
        dialogs = []
        for key in group:
            row = pool[key]
            state = replay(row["start"], row["edits"], set(row["remove"]))
            task = (
                "Current record: " + compact(row["current"]) + "\nRequired final record after undo: " + compact(state)
            )
            dialogs.append(
                [
                    {
                        "role": "system",
                        "content": "Prepare one verified teaching example. Advice from the critic: " + note,
                    },
                    {
                        "role": "user",
                        "content": task
                        + "\nGive the minimal patch to get from Current to Required. Include only changed keys with their target values. Output JSON only. Use {} if identical.",
                    },
                ]
            )
        answers = generate(teacher, dialogs, limit=40, batch=64)
        revisions.update(zip(group, answers, strict=True))
        sys.stdout.write(f"Revised {len(revisions)}/{len(failed)}\n")
    (ROOT / "revisions.json").write_text(compact({"note": note, "updates": revisions}))
    fixed = sum(grade(pool[k], s)["exact"] for k, s in revisions.items())
    sys.stdout.write(f"Repaired {fixed} of {len(failed)}\n")


if __name__ == "__main__":
    revise()
