"""Add self-checked single-field lessons and reserve separate multi-field cases for transfer."""

import argparse
import random
from pathlib import Path

from field_actions import LETTERS, choices
from split_decisions import history_question, training_rows
from world import compact, replay

SEEDS = (40031, 40583, 41443)
SCHEMAS = {
    "catering": {
        "main": "rice couscous noodles beans corn grits",
        "sauce": "tahini salsa pesto mayo yogurt relish",
        "fruit": "pineapple pear mango fig grape apple",
        "drink": "juice lemonade tea soda water milk",
        "service": "tray delivery pickup buffet counter table",
    },
    "shipping": {
        "carrier": "C31 C32 C33 C34 C35 C36",
        "dock": "D5 D6 D7 D8 D9 D10",
        "wrap": "wool paper bubble cloth foam straw",
        "speed": "overnight priority economy ground air express",
        "bin": "B82 B83 B84 B85 B86 B87",
    },
    "broadcast": {
        "lens": "macro normal fisheye zoom wide prime",
        "angle": "high low overhead side close eye",
        "rig": "cart tripod jib dolly crane handheld",
        "filter": "coral sepia cool mist polar warm",
        "backdrop": "beach office street forest pond home",
    },
}
REQUESTS = (
    (
        "Go back on everything you changed.",
        "Undo your changes to {} and nothing else.",
        "Undo your edits, with the exception of {}.",
    ),
    ("Remove every edit you made here.", "Please revert only your edits on {}.", "Roll back your work except for {}."),
    (
        "I need all your edits undone.",
        "Just undo what you did to {}.",
        "Leave {} untouched and undo all your other changes.",
    ),
)


def extra_lessons(*, suffix=False):
    rng = random.Random(29303)
    for i in range(8192):
        key = rng.choice(("shape_id", "material", "jacket", "series", "granularity", "coating", "shift", "locale"))
        size = rng.randint(3, 8)
        tokens = rng.sample(
            [
                "north",
                "west",
                "south",
                "east",
                "round",
                "square",
                "bright",
                "dark",
                "deep",
                "pale",
                "large",
                "small",
                "cold",
                "hot",
                "flat",
                "curved",
            ],
            size,
        )
        if i % 3 == 0:
            tokens = [f"R{v}" for v in rng.sample(range(100, 1000), size)]
        if i % 3 == 1:
            tokens = [f"p{v}.{v % 5}" for v in rng.sample(range(1, 60), size)]
        start = {key: rng.choice(tokens)}
        steps = rng.randint(2, 12)
        p = rng.uniform(0.2, 0.9)
        edits = [
            (
                "You" if rng.random() < p else rng.choice(("Remy", "Fay", "Ed", "Samir", "Owen")),
                key,
                rng.choice(tokens),
            )
            for _ in range(steps)
        ]
        if suffix:
            # Use the same last two writes, folding the earlier prefix into the starting value.
            start = replay(start, edits[:-2], set())
            edits = edits[-2:]
        now = replay(start, edits, set())
        row = {"start": start, "edits": edits, "current": now}
        survivor = replay(start, edits, {key})[key]
        assert survivor == next((v for a, _, v in reversed(edits) if a != "You"), start[key])
        menu = choices(row, key)
        label = menu.index(None if survivor == now[key] else survivor)
        yield {"messages": [*history_question(row, key), {"role": "assistant", "content": LETTERS[label]}]}


def lessons(*, suffix=False):
    examples = [*training_rows("bounded"), *extra_lessons(suffix=suffix)]
    assert len(examples) == 16384
    random.Random(29191).shuffle(examples)
    return examples


def fresh(seed):
    rng = random.Random(seed)
    rows = []
    for index in range(64):
        domain = rng.choice(list(SCHEMAS))
        schema = {k: v.split() for k, v in SCHEMAS[domain].items()}
        while True:
            start = {k: rng.choice(values) for k, values in schema.items()}
            edits = []
            for key, values in schema.items():
                for _ in range(rng.randint(2, 9)):
                    actor = rng.choice(["You", "You", "Vera", "Zain", "Alexis"])
                    edits.append((actor, key, rng.choice(values)))
            rng.shuffle(edits)
            current = replay(start, edits, set())
            named = rng.sample(list(schema), rng.randint(1, 3))
            scopes = (set(schema), set(named), set(schema) - set(named))
            pair = []
            for mode in rng.sample([(0, 1), (1, 2), (0, 2)][index % 3], 2):
                target = replay(start, edits, scopes[mode])
                patch = {k: v for k, v in target.items() if v != current[k]}
                names = named[0] if len(named) == 1 else ", ".join(named[:-1]) + " and " + named[-1]
                request = rng.choice(REQUESTS)[mode].format(names)
                pair.append(
                    {
                        "domain": domain,
                        "start": start,
                        "edits": edits,
                        "current": current,
                        "prompt": request,
                        "patch": patch,
                        "remove": sorted(scopes[mode]),
                        "skill": "mixed depth",
                    }
                )
            if pair[0]["patch"] != pair[1]["patch"]:
                break
        rows.extend(pair)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--suffix", action="store_true", help="Train on matched two-edit histories in the added examples."
    )
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text("".join(compact(e) + "\n" for e in lessons(suffix=args.suffix)))
