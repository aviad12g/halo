"""Score unchanged split interface on version histories and unrelated skill probes."""

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from string import ascii_lowercase

from field_actions import LETTERS, decisions
from release_cases import cases
from split_decisions import assemble, dialog, mention, queries
from verify_edits import proposed_action
from world import compact, replay, score

ADAPTER = "AviadCoh/keep-their-edits-v2"
REVISION = "c11c6ababd1569d19f6ac973eb1c27afe9153df9"
DATA = "e2beb6a864395cd028fcc04565822a05b43f5a84b52a92b35b717d062364d622"
FAMILIES = ("sums", "alphabet", "order", "reverse")


def probes(seed=23711):
    rng = random.Random(seed)
    for family in FAMILIES:
        positions = list(range(4)) * 16
        rng.shuffle(positions)
        for pos in positions:
            names = rng.sample(
                [
                    "Alice",
                    "Ben",
                    "Chloe",
                    "David",
                    "Ella",
                    "Finn",
                    "Grace",
                    "Hugo",
                    "Ida",
                    "Joel",
                    "Kara",
                    "Leo",
                    "Mina",
                    "Nia",
                    "Omar",
                    "Piper",
                ],
                4,
            )
            if family == "sums":
                a, b = rng.sample(range(12, 170), 2)
                question = f"What is {a} + {b}?"
                ans = str(a + b)
                wrong = [str(a + b + i) for i in rng.sample([-20, -10, -2, -1, 1, 2, 10, 20], 3)]
            if family == "alphabet":
                tokens = ["".join(rng.sample(ascii_lowercase, 5)) for _ in range(4)]
                question = "Which string comes first alphabetically? " + ", ".join(tokens)
                ans, *wrong = sorted(tokens)
            if family == "order":
                facts = [f"{x} finished before {y}." for x, y in zip(names[:-1], names[1:], strict=True)]
                rng.shuffle(facts)
                question = " ".join(facts) + " Who finished first?"
                ans, *wrong = names
            if family == "reverse":
                token = "".join(rng.sample(ascii_lowercase, 6))
                question = f"Reverse the letters in {token}."
                ans = token[::-1]
                wrong = [token, ans[1:] + ans[0], ans[:2] + ans[3] + ans[2] + ans[4:]]
            rng.shuffle(wrong)
            options = wrong[:pos] + [ans] + wrong[pos:]
            assert len(set(options)) == 4
            menu = "\n".join(f"{k} {v}" for k, v in zip(LETTERS[:4], options, strict=True))
            yield (
                family,
                dialog(
                    "Answer with the letter of the correct option.",
                    question + "\n" + menu,
                ),
                pos,
                dialog(
                    "Answer with only the requested number, name or string. Do not explain.",
                    question,
                ),
                ans,
            )


def literal(row):
    return sorted(
        k
        for k in row["current"]
        if k in re.findall(r"[@a-zA-Z0-9_/-]+(?:\.[a-zA-Z0-9_/-]+)*", row["prompt"].splitlines()[-1])
    )


def read(path):
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == DATA
    rows = cases([json.loads(line) for line in data.splitlines()])
    visible = [{k: r[k] for k in ("start", "current", "edits", "prompt")} for r in rows]
    return rows, visible


def apply(rows, labels):
    # Same predicted scopes and values. Match whole dependency names in the assembly step only.
    actions = []
    proposals = []
    for row, (scope, *values) in zip(rows, zip(*[iter(labels)] * 4, strict=True), strict=True):
        fields = sorted(row["current"])
        named = set(literal(row))
        keep = (set(fields), named, set(fields) - named)[scope]
        actions.extend([choice if k in keep else 0 for k, choice in zip(fields, values, strict=True)])
        target = replay(row["start"], row["edits"], keep)
        proposals.append(compact({k: v for k, v in target.items() if row["current"][k] != v}))
    return decisions(rows, actions), proposals


def infer(rows, directory, adapter_id, revision):
    from evaluate import generate, load_model  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from select_actions import classify_actions  # noqa: PLC0415

    adapter = snapshot_download(
        adapter_id,
        revision=revision,
        allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
    )
    engine = load_model()
    checks = list(probes())
    for name in ("base", "submitted"):
        if name == "submitted":
            engine = PeftModel.from_pretrained(engine[0], adapter).eval(), engine[1]
        choices = classify_actions(engine, list(queries(rows)), 32)
        mc = classify_actions(engine, [(q, 4) for _, q, _, _, _ in checks], 32)
        free = generate(engine, [q for _, _, _, q, _ in checks], limit=16, batch=16)
        (directory / (name + ".json")).write_text(compact({"actions": choices, "mc": mc, "free": free}) + "\n")
        sys.stdout.write(f"SCORED {name} {len(choices)} {len(mc)} {len(free)}\n")


def report(rows, visible, directory):
    result = {"pairs_with_overlapping_names": sum(set(mention(r)) != set(literal(r)) for r in visible[::2])}
    for name in ("base", "submitted"):
        out = json.loads((directory / (name + ".json")).read_bytes())
        labels = out["actions"]
        assert all(0 <= a < n for a, (_, n) in zip(labels, queries(visible), strict=True))
        standard = assemble(visible, labels)
        hybrid = [proposed_action(r, k) for r, k in zip(visible, labels[::4], strict=True)]
        fixed, fixed_replay = apply(visible, labels)
        study = {
            k: score(rows, v)
            for k, v in [
                ("split", standard),
                ("scope_plus_replay", hybrid),
                ("whole_names", fixed),
                ("whole_names_plus_replay", fixed_replay),
            ]
        }
        study["scope_correct"] = sum(k == r["scope"] for k, r in zip(labels[::4], rows, strict=True))
        checks = list(probes())
        for f in FAMILIES:
            sub = [
                (a == i, b == s)
                for (family, _, i, _, s), a, b in zip(checks, out["mc"], out["free"], strict=True)
                if family == f
            ]
            study[f] = {
                "mc": sum(a for a, b in sub),
                "free": sum(b for a, b in sub),
                "count": len(sub),
            }
        result[name] = study
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ranges", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "evidence" / "transfer")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--adapter", default=ADAPTER)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    gold, inputs = read(args.ranges)
    if args.run:
        args.out.mkdir(exist_ok=False, parents=True)
        infer(inputs, args.out, args.adapter, args.revision)
    sys.stdout.write(json.dumps(report(gold, inputs, args.out), indent=2) + "\n")
