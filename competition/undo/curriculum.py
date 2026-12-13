"""A model plans lessons, a separate model critiques instruction and student errors, and a simulator checks labels."""

import gc
import json
import re
import sys
from pathlib import Path

import torch
from evaluate import generate, load_model
from world import SKILLS, compact, examples, grade, messages, score

TEACHER = ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28")
CRITIC = ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554")
GUIDE = """Design a curriculum for a small assistant learning selective undo. Every lesson contains two histories with identical current values but different ideal JSON patches. Applications differ at test time.
Six possible lessons in this exact order:
owner = a single edit by you versus a coworker
later = your edit was overwritten by you versus a coworker
earlier = your edit follows your own versus another person's edit
repeat = long chain of edits where you must sometimes restore an intermediate value
only = undo all versus undo only one specified field
except = undo all versus keep a named field and undo the rest.
An independent simulator labels each exercise and checks every answer."""
PLAN = """Allocate training among the six lessons. Give each at least 1 and at most 50 weight units. Higher weights buy more examples. Reply with a JSON array of six positive integer weights in the stated order followed by one sentence explaining the choice. Do not write code."""
ROOT = Path("/tmp/keep-edits")


def consult(engine, question, limit=256):
    return generate(engine, [[{"role": "user", "content": question}]], limit=limit)[0]


def allocate(engine, context):
    question = GUIDE + "\n" + context + "\n" + PLAN
    for _ in range(3):
        raw = consult(engine, question)
        sys.stdout.write(f"PROPOSAL {raw[:500]}\n")
        m = re.search(r"\[\s*\d+(?:\s*,\s*\d+){5}\s*\]", raw.replace(chr(34), ""))
        if m:
            values = json.loads(m[0])
            if all(1 <= n <= 50 for n in values):
                return {"weights": values, "answer": raw}
        question += "\nReturn only the 6-element JSON array with integers from 1 through 50."
    # Force a single 1-9 priority decision per skill if the free response breaks the schema.
    model, tok = engine
    priorities = []
    for skill in SKILLS:
        q = (
            GUIDE
            + "\n"
            + context
            + f"\nRate the training priority of {skill} on a scale from 1 to 9. Reply with one digit."
        )
        prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        tokens = tok(prompt, return_tensors="pt").to("cuda")
        digits = [tok.encode(str(i), add_special_tokens=False)[0] for i in range(1, 10)]
        with torch.inference_mode():
            logits = model(**tokens, logits_to_keep=1).logits[0, -1, digits]
        priorities.append(int(logits.argmax()) + 1)
    return {"weights": priorities, "answer": raw, "mode": "constrained per skill"}


def analyze(rows, answers):
    parts = []
    for skill in SKILLS:
        sub = [(r, a) for r, a in zip(rows, answers, strict=True) if r["skill"] == skill]
        stats = score([r for r, a in sub], [a for r, a in sub])
        parts.append(skill + " " + compact(stats))
        for r, a in sub:
            if not grade(r, a)["exact"]:
                parts.append(r["prompt"] + "\nStudent " + a[:180] + "\nExpected " + compact(r["patch"]))
                break
    return "\n".join(parts)


def design():
    probes = examples("probe", 812, 48)
    student = load_model()
    answers = generate(student, [messages(r) for r in probes])
    report = analyze(probes, answers)
    del student
    gc.collect()
    torch.cuda.empty_cache()
    teacher = load_model(*TEACHER)
    standard = allocate(teacher, "Design introductory training without student feedback.")
    intro = compact(standard) + "\nExamples of the initial teaching material:\n"
    intro += "\n".join(r["prompt"] + "\nAnswer " + compact(r["patch"]) for r in examples("lessons", 217, 6)[::2])
    context = "First proposal: " + intro + "\nStudent diagnostic on separate library records:\n" + report
    direct = allocate(teacher, context + "\nAdapt the first curriculum to this evidence.")
    critic = load_model(*CRITIC)
    note = consult(
        critic,
        GUIDE
        + "\n"
        + context
        + "\nIn 130 words or fewer, write three short bullet points to the teacher. No greeting or praise. First quote a concrete incorrect patch from the library probe and give the correct patch. Second identify the teaching gap in the initial plan that could explain this. Third recommend a weight change and predict a measurable effect. Do not provide a full weight array.",
        limit=600,
    )
    sys.stdout.write(f"NOTE {note}\n")
    coached = allocate(
        teacher,
        context + "\nAdapt the first curriculum to this evidence. Follow the independent critic's advice:\n" + note,
    )
    record = {
        "standard": standard,
        "direct": direct,
        "coached": coached,
        "note": note,
        "diagnostic": report,
        "predictions": answers,
    }
    (ROOT / "plans.json").write_text(compact(record))


if __name__ == "__main__":
    design()
