"""Factual npm dependency values in release order, with simulated requests and edit ownership."""

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

from world import compact, replay

PROJECTS = (
    "vite",
    "prettier",
    "eslint",
    "rollup",
    "webpack",
    "vitest",
    "nuxt",
    "typescript",
    "esbuild",
    "astro",
)
SECTIONS = ("dependencies", "devDependencies")
REQUESTS = (
    (
        "Please revert your version edits in this manifest.",
        "Revert just your changes to {}.",
        "Undo your updates but leave {} as is.",
    ),
    (
        "Pull out every version bump you made.",
        "Back out your edits on {} alone.",
        "Take out all your edits apart from the one on {}.",
    ),
    (
        "Drop your edits across the whole file.",
        "For {}, reverse what you did. Keep the rest intact.",
        "Keep your edits on {} and roll back your other edits.",
    ),
)


def windows(project):
    with urlopen("https://registry.npmjs.org/" + project, timeout=60) as resp:
        package = json.load(resp)
    releases = []
    for ver, data in package["versions"].items():
        date = package["time"].get(ver, "")
        if (
            re.fullmatch(r"\d+\.\d+\.\d+", ver)
            and "2019" <= date < "2026"
            and data.get("license") in ("MIT", "Apache-2.0", "ISC")
        ):
            releases.append((date, tuple(map(int, ver.split("."))), ver))
    high = (-1,)
    group = []
    for _, number, ver in sorted(releases):
        if number <= high:
            continue
        if number[0] != high[0]:
            group = []
        high = number
        group.append(ver)
        if len(group) < 11:
            continue
        for section in SECTIONS:
            records = [package["versions"][v].get(section, {}) or {} for v in group]
            fields = {}
            for dep in sorted(set.intersection(*(set(r) for r in records))):
                if not re.fullmatch(r"(?:@[a-z0-9._-]+/)?[a-z0-9._-]+", dep):
                    continue
                seq = [r[dep] for r in records]
                if not all(re.fullmatch(r"[\^~]?\d+\.\d+\.\d+", v) for v in seq):
                    continue
                events = [[idx, v] for idx, v in enumerate(seq) if idx == 0 or seq[idx - 1] != v]
                if 2 <= len(events) <= 7:
                    fields[dep] = events
            order = sorted(fields)
            random.Random("/".join((project, group[0], section))).shuffle(order)
            for offset in range(0, len(order) - 2, 3):
                selected = order[offset : offset + 3]
                yield {
                    "project": project,
                    "section": section,
                    "releases": group,
                    "ranges": {k: fields[k] for k in selected},
                }
        group = group[-1:]


def snapshot():
    data = []
    for project in PROJECTS:
        chunk = list(windows(project))
        sys.stdout.write(f"{project} {len(chunk)}\n")
        data.extend(chunk)
    random.Random(37521).shuffle(data)
    return data[:240]


def cases(data):
    rows = []
    rng = random.Random(38033)
    for index, item in enumerate(data):
        fields = sorted(item["ranges"])
        start = {k: item["ranges"][k][0][1] for k in fields}
        current = {k: item["ranges"][k][-1][1] for k in fields}
        events = sorted((i, k, v) for k in fields for i, v in item["ranges"][k][1:])
        pivot = rng.choice(fields)
        at = max(j for j, (_, k, _) in enumerate(events) if k == pivot)
        mode = index % 3
        # Exclude a different field so the pivot is always in scope.
        named = rng.choice([k for k in fields if k != pivot]) if mode == 2 else pivot
        allowed = (set(fields), {named}, set(fields) - {named})[mode]
        request = rng.choice(REQUESTS)[mode].format(named)
        actors = [rng.choice(["You", "Colleague"]) for _ in events]
        if current[pivot] == start[pivot]:
            previous = max(j for j, (_, k, _) in enumerate(events[:at]) if k == pivot)
            actors[previous] = "Colleague"
        for who in rng.sample(["Colleague", "You"], 2):
            actors[at] = who
            edits = [[a, k, v] for a, (_, k, v) in zip(actors, events, strict=True)]
            assert replay(start, edits, set()) == current
            goal = replay(start, edits, allowed)
            patch = {k: v for k, v in goal.items() if current[k] != v}
            rows.append(
                {
                    "start": start,
                    "current": current,
                    "edits": edits,
                    "prompt": request,
                    "patch": patch,
                    "remove": sorted(allowed),
                    "scope": mode,
                }
            )
        if rows[-1]["patch"] == rows[-2]["patch"]:
            raise ValueError("Pivot does not change target")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    data = snapshot()
    sys.stdout.write(f"{len(cases(data))} {Counter(i['project'] for i in data)}\n")
    path.write_text("".join(compact(i) + "\n" for i in data))
