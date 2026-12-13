"""Recompute both experiments and a paired bootstrap using the recorded predictions. No GPU is needed."""

import argparse
import json
import math
import random
import sys
from pathlib import Path

from lessons import ARMS
from world import SEEDS, SKILLS, compact, examples, grade, score


def compare(new, old):
    differences = [a - b for a, b in zip(new, old, strict=True)]
    rng = random.Random(771)
    n = len(differences)
    boot = sorted(sum(rng.choices(differences, k=n)) / n * 100 for _ in range(10000))
    discordant = sum(map(abs, differences))
    wins, losses = differences.count(1), differences.count(-1)
    p = min(1, 2 * sum(math.comb(discordant, i) for i in range(min(wins, losses) + 1)) / 2**discordant)
    return {
        "better": wins,
        "worse": losses,
        "ties": differences.count(0),
        "diff_pp": 100 * sum(differences) / n,
        "pair_bootstrap_95_pp": [boot[249], boot[9749]],
        "mcnemar_two_sided": p,
    }


def rescore(folder, part, seeds):
    results = {}
    paired = {}
    for arm in ["base", *ARMS, "leave", "reset"]:
        all_rows = []
        all_outputs = []
        counts = {}
        for seed in seeds:
            rows = examples(part, seed, 48)
            if arm in ["leave", "reset"]:
                outputs = ["{}" if arm == "leave" else compact(r["start"]) for r in rows]
            else:
                outputs = json.loads((folder / arm / f"{seed}.json").read_text())
            summary = score(rows, outputs)
            if arm not in ["leave", "reset"]:
                assert f"RESULT {seed} {compact(summary)}" in (folder / f"scores-{arm}.txt").read_text()
            counts[str(seed)] = summary
            all_rows.extend(rows)
            all_outputs.extend(outputs)
        records = list(zip(all_rows, all_outputs, strict=True))
        by_skill = {}
        for skill in SKILLS:
            subset = [(r, v) for r, v in records if r["skill"] == skill]
            by_skill[skill] = score([r for r, _ in subset], [v for _, v in subset])
        results[arm] = {"total": score(all_rows, all_outputs), "seeds": counts, "by_skill": by_skill}
        ok = [grade(r, v)["exact"] for r, v in records]
        paired[arm] = [int(a and b) for a, b in zip(ok[::2], ok[1::2], strict=True)]
    comparisons = {k: compare(paired["coached"], paired[k]) for k in ("base", "standard", "direct")}
    return {"results": results, "comparison": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).parent / "evidence"
    if args.pilot:
        report = rescore(root / "proof", "test", SEEDS)
    else:
        report = rescore(root / "fields" / "proof", "transfer", (4133, 5147, 6151))
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
