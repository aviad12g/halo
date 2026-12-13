"""Frozen stress test with four fields, revisited values, 16 edits, and two named fields per request."""

import random

from world import compact, replay

SEEDS = (17903, 18121, 19333)
SCHEMAS = {
    "pottery order": {
        "glaze": "clear celadon iron ash rutile",
        "clay": "red white black buff grey",
        "shape": "bowl cup dish vase jar",
        "kiln": "K32 K34 K33 K36 K37",
    },
    "theatre cue": {
        "curtain": "open shut left right split",
        "lamp": "amber lime cyan violet indigo",
        "sound": "bell chime wind birds waves",
        "prop": "chair cane table book crown",
    },
    "garden bed": {
        "crop": "basil parsley sage mint chives",
        "mulch": "straw leaves bark gravel moss",
        "season": "winter spring summer autumn perennial",
        "watering": "drip timer mist manual rainfall",
    },
}
REQUESTS = (
    ("Take back your work on {} and {} only.", "Undo your work everywhere except {} and {}."),
    ("Limit the undo of your changes to {} and {}.", "Leave {} and {} as they are. Undo the rest of your changes."),
    ("For just {} and {}, undo your edits.", "Undo your edits to every field other than {} and {}."),
)


def challenge(seed):
    rng = random.Random(seed)
    rows = []
    for _ in range(64):
        while True:
            domain = rng.choice(list(SCHEMAS))
            values = {k: v.split() for k, v in SCHEMAS[domain].items()}
            start = {k: rng.choice(v) for k, v in values.items()}
            edits = []
            for _step in range(4):
                for key in rng.sample(list(values), 4):
                    actor = rng.choice(["You", "You", "Jun", "Azra", "Kai"])
                    edits.append((actor, key, rng.choice(values[key])))
            current = replay(start, edits, set())
            if replay(start, edits, set(start)) != current:
                break
        named = rng.sample(list(values), 2)
        log = "\n".join(f"{a} set {k} to {v}" for a, k, v in edits)
        text = f"Shared {domain}\nStart {compact(start)}\n{log}\nCurrent {compact(current)}"
        pair = []
        for i, form in enumerate(rng.choice(REQUESTS)):
            target = set(named) if i == 0 else set(values) - set(named)
            goal = replay(start, edits, target)
            patch = {k: v for k, v in goal.items() if current[k] != v}
            pair.append(
                {
                    "domain": domain,
                    "start": start,
                    "edits": edits,
                    "current": current,
                    "prompt": text + "\n" + form.format(*named),
                    "patch": patch,
                    "remove": sorted(target),
                    "skill": "two named fields",
                }
            )
        assert pair[0]["patch"] != pair[1]["patch"]
        rng.shuffle(pair)
        rows.extend(pair)
    return rows
