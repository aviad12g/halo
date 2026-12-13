"""A paired simulator for selective undo on shared records. All writes are absolute assignments."""

import json
import random
from collections import Counter

SCHEMAS = {
    "reserve": {
        "conference": {
            "keynote": "Matteo Helena Tamar Rowan Lee Ava",
            "track": "systems education design policy linguistics humanities",
            "building": "H1 C2 E9 T6 R8 W3",
        },
        "aquarium": {
            "tank": "K1 K2 K3 K4 K5 K6",
            "species": "goby tang wrasse tetra barb guppy",
            "habitat": "river mangrove reef marsh lagoon shore",
        },
        "tailor": {
            "fabric": "linen cotton rayon wool velvet cashmere",
            "pattern": "dots plaid stripes floral check solid",
            "size": "XS S M L XL XXL",
        },
    },
    "review": {
        "podcast": {
            "host": "Alex Omri Ali Pat Cameron Dani",
            "topic": "finance weather games literature science cinema",
            "language": "Greek Dutch Korean Arabic Hebrew German",
        },
        "railway": {
            "platform": "A7 B9 C8 D6 E2 F1",
            "destination": "Prague Helsinki Madrid Zagreb Stockholm Dublin",
            "ticket": "single return flex saver first group",
        },
        "bakery": {
            "filling": "cherry plum peach apple nut almond",
            "icing": "lemon orange vanilla banana berry cocoa",
            "shape": "round square oval heart star crescent",
        },
    },
    "audit": {
        "observatory": {
            "telescope": "Hubble Webb Spitzer Chandra Kepler Gaia",
            "filter": "infrared optical ultraviolet radio visible broadband",
            "object": "Mars Venus Saturn Jupiter Neptune Uranus",
        },
        "workshop": {
            "station": "S10 S11 S12 S13 S14 S15",
            "material": "brass aluminum copper silver zinc tin",
            "finish": "gloss matte satin mirror brushed plain",
        },
        "garden": {
            "crop": "bean basil pepper mint kale lettuce",
            "plot": "Alpha Beta Delta Gamma Theta Sigma",
            "irrigation": "drip sprinkler soak furrow manual spray",
        },
    },
    "lessons": {
        "meeting": {
            "room": "Oak Elm Pine Birch Rose Ash",
            "day": "Mon Tue Wed Thu Fri Sat",
            "time": "9am 10am 2pm 4pm 5pm 8pm",
        },
        "project": {
            "stage": "todo active ready done paused archived",
            "owner": "Red Blue Gold Gray Jade Pink",
            "priority": "P0 P1 P2 P3 P4 P5",
        },
        "playlist": {
            "theme": "folk rock jazz pop soul punk",
            "mode": "shuffle fixed loop radio calm party",
            "color": "lilac blue navy moss amber tan",
        },
    },
    "probe": {
        "library": {
            "shelf": "West East South North Upper Main",
            "format": "paper audio ebook scan print disc",
            "aisle": "A2 B3 C4 D5 E6 F7",
        },
    },
    "transfer": {
        "rental": {
            "vehicle": "coupe sedan van jeep bus scooter",
            "pickup": "Pier Park Hill Bay Lake Ridge",
            "duration": "hour weekend fortnight week month year",
        },
        "exhibition": {
            "gallery": "Stone Light Sky Dawn Cloud Pearl",
            "medium": "ink oil glass wood silk clay",
            "period": "early modern classic recent future vintage",
        },
        "concert": {
            "venue": "Forum Loft Dome Arena Hall Court",
            "seat": "front balcony floor left right middle",
            "pass": "guest student senior family staff regular",
        },
    },
    "test": {
        "shipment": {
            "depot": "Oslo Lima Kyoto Bern Cairo Rome",
            "speed": "next express rush ground air economy",
            "carrier": "Nova Acme Swift Arrow Beam Kite",
        },
        "catering": {
            "drink": "tea soda water milk juice punch",
            "dish": "rice soup pasta toast curry salad",
            "dessert": "pie cake pear tart melon fudge",
        },
        "magazine": {
            "section": "art news views music life travel",
            "font": "serif mono sans script bold light",
            "edition": "winter spring summer autumn weekly daily",
        },
    },
}
NAMES = {
    "reserve": ["Rina", "Theo", "Luz"],
    "review": ["Nia", "Ben", "Ori"],
    "audit": ["Lea", "Zev", "Uma"],
    "transfer": ["Nico", "Yara", "Sol"],
    "lessons": ["Ira", "Mira", "Jo"],
    "probe": ["Elio", "Tali"],
    "test": ["Noor", "Rae", "Bo"],
}
REQUESTS = {
    "reserve": [
        (
            "Would you undo whatever you changed on this entry?",
            "Please undo what you did to {}. The rest should stay the same.",
            "Please undo your updates, leaving the current {} in place.",
        ),
        (
            "Roll back the work you did on this item, please.",
            "It's just {} that I want your work rolled back on.",
            "The {} is fine. Roll back everything else you changed.",
        ),
        (
            "I need all your edits to this entry taken back.",
            "Take your edits back on {} alone.",
            "Take your edits back on everything except {}.",
        ),
        (
            "Revert all of your contributions here, thanks.",
            "Revert your contributions to {} without affecting anything else.",
            "Revert all of your contributions other than {}.",
        ),
    ],
    "review": [
        (
            "I'd like you to revert your part of this update.",
            "Of all your changes, please reverse just those affecting {}.",
            "I like the current {}. Undo your changes everywhere else.",
        ),
        (
            "Can we get rid of the edits you made?",
            "Leave the rest in place and undo your work on {}.",
            "Undo what you did, with one exception: {}.",
        ),
        (
            "Please roll back the whole set of changes you made here.",
            "Just take back your changes to the {} field, thanks.",
            "Take back your edits to the other fields and let {} stand.",
        ),
        (
            "Could you remove your contributions to this record?",
            "Could you remove your contributions to {} alone?",
            "Could you remove your contributions apart from the ones to {}?",
        ),
    ],
    "audit": [
        (
            "Back out all of your updates, preserving the other editors' work.",
            "Back out your updates to {} alone. Keep the rest intact.",
            "Back out your updates but spare the {} field.",
        ),
        (
            "Please roll back what you did here.",
            "Please roll back what you did to {} and to no other field.",
            "Please roll back what you did except on {}.",
        ),
        (
            "I want your changes reversed.",
            "The only field where I want your changes reversed is {}.",
            "Leave {} alone. I want your changes reversed everywhere else.",
        ),
    ],
    "lessons": [
        ("Undo your edits.", "Undo only your edits to {}.", "Undo your edits except for {}."),
        (
            "Roll back all your changes.",
            "Revert your changes to {} only.",
            "Keep {} as it is but revert your other edits.",
        ),
        ("Take back everything you did.", "Undo just what you did to {}.", "Undo your work, leaving {} alone."),
    ],
    "probe": [("Reverse your work.", "Reverse your work on {} alone.", "Reverse your work apart from {}.")],
    "transfer": [
        (
            "Please undo every change you made.",
            "I want just your {} changes undone.",
            "Undo the changes you made, but keep {} untouched.",
        ),
        (
            "Cancel your edits to this record.",
            "Do not touch other fields. Reverse your edits to {}.",
            "Reverse your edits to everything other than {}.",
        ),
        (
            "Can you take back your work here?",
            "Please undo what you did to {} only.",
            "Keep the latest {} value and undo your remaining edits.",
        ),
    ],
    "test": [
        (
            "Remove the effects of your work.",
            "Take back your updates to {} and nothing else.",
            "Leave {} untouched and take back the rest of your work.",
        ),
        (
            "Revert everything you changed here.",
            "For {} alone, roll back what you changed.",
            "Keep the current {}. Reverse all your other changes.",
        ),
    ],
}
SKILLS = ("owner", "later", "earlier", "repeat", "only", "except")
SYSTEM = (
    "You are the editor named You. Each line is an absolute assignment, oldest first. "
    "Undo the requested edits by replaying the history without those assignments. "
    "Keep other editors' assignments. Return only a JSON object mapping fields that must change to restored "
    "string values. Omit unchanged fields. Return {} if no write is needed."
)
SEEDS = (1019, 2027, 3041)


def compact(data):
    return json.dumps(data, separators=(",", ":"), sort_keys=True)


def replay(start, events, remove):
    state = dict(start)
    for actor, field, value in events:
        if actor != "You" or field not in remove:
            state[field] = value
    return state


def pair(rng, split, skill):
    domain = rng.choice(list(SCHEMAS[split]))
    schema = SCHEMAS[split][domain]
    f, g, h = rng.sample(list(schema), 3)
    other, third = rng.sample(NAMES[split], 2)
    pool = {key: rng.sample(values.split(), 5) for key, values in schema.items()}
    start = {key: values[0] for key, values in pool.items()}
    all_undo, only, exclude = rng.choice(REQUESTS[split])
    # A pair differs in a single actor or instruction, with identical field values throughout.
    roles = {
        "owner": [None],
        "later": ["You", None],
        "earlier": [None, "You"],
        "repeat": [other, None, "You"],
        "only": ["You"],
        "except": [other, "You"],
    }[skill]
    events = [(a, f, pool[f][i + 1]) for i, a in enumerate(roles)]
    padding = [(third, h, pool[h][1]), (rng.choice([other, "You"]), g, pool[g][1])]
    if rng.random() < 0.5:
        padding.append((rng.choice(["You", third]), h, pool[h][2]))
    order = sorted(rng.sample(range(len(events) + len(padding)), len(padding)))
    for pos, event in zip(order, padding, strict=True):
        events.insert(pos, event)
    pair_rows = []
    for flag in rng.sample([False, True], 2):
        edits = [(a or ("You" if flag else other), k, v) for a, k, v in events]
        target = set(schema)
        request = all_undo
        if flag and skill == "only":
            target = {h}
            request = only.format(h)
        if flag and skill == "except":
            target.remove(f)
            request = exclude.format(f)
        now = replay(start, edits, set())
        goal = replay(start, edits, target)
        patch = {k: v for k, v in goal.items() if now[k] != v}
        log = "\n".join(f"{a} set {k} to {v}" for a, k, v in edits)
        prompt = f"Shared {domain}\nStart {compact(start)}\n{log}\nCurrent {compact(now)}\n{request}"
        pair_rows.append(
            {
                "skill": skill,
                "domain": domain,
                "start": start,
                "edits": edits,
                "remove": sorted(target),
                "current": now,
                "prompt": prompt,
                "patch": patch,
            }
        )
    assert pair_rows[0]["current"] == pair_rows[1]["current"] and pair_rows[0]["patch"] != pair_rows[1]["patch"]
    return pair_rows


def examples(split, seed, count, plan=SKILLS):
    rng = random.Random(seed)
    rows = []
    seen = set()
    for i in range(count):
        for _ in range(100):
            mates = pair(rng, split, plan[i % len(plan)])
            if not any(m["prompt"] in seen for m in mates):
                break
        else:
            raise RuntimeError("could not draw a unique pair")
        for m in mates:
            seen.add(m["prompt"])
            rows.append(m)
    return rows


def messages(row, answer=False):
    result = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["prompt"]}]
    if answer:
        result.append({"role": "assistant", "content": compact(row["patch"])})
    return result


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate JSON key")
    return dict(pairs)


def grade(row, raw):
    try:
        action = json.loads(raw, object_pairs_hook=unique)
        if not isinstance(action, dict) or any(not isinstance(v, str) for v in action.values()):
            raise ValueError("expected a string-valued object")
    except (ValueError, TypeError):
        return {"exact": False, "invalid": True, "collateral": False, "excess": False}
    goal = row["current"] | row["patch"]
    collateral = any(k not in row["patch"] and row["current"].get(k) != v for k, v in action.items())
    excess = bool(action.keys() - row["patch"].keys())
    return {
        "exact": row["current"] | action == goal and not excess,
        "invalid": False,
        "collateral": collateral,
        "excess": excess,
    }


def score(rows, outputs):
    grades = [grade(row, s) for row, s in zip(rows, outputs, strict=True)]
    counts = Counter()
    for item in grades:
        counts.update(item)
    counts["both"] = sum(a["exact"] and b["exact"] for a, b in zip(grades[::2], grades[1::2], strict=True))
    counts["cases"] = len(rows)
    counts["pairs"] = len(rows) // 2
    return dict(counts)
