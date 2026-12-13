"""Rescore paired actions from the recorded runs, including collateral damage and separate training seeds."""

import argparse
import json
import sys
from pathlib import Path

from focus import AUDIT, PLANS, audit_rows
from scope import ARMS, SEEDS, review
from split_decisions import CONTROLS, assemble, reserve
from split_decisions import SEEDS as FINAL_SEEDS
from world import SKILLS, compact, examples, grade, score

TRAIN = (421, 725, 951)
HISTORICAL = (4133, 5147, 6151)


def experiment(folder, kind):
    if kind == "focus":
        arms, primary, earlier = PLANS, AUDIT, HISTORICAL
    elif kind == "scope":
        arms, primary, earlier = ARMS, SEEDS, AUDIT
    elif kind == "followup":
        arms, primary, earlier = tuple(CONTROLS), FINAL_SEEDS, AUDIT
    else:
        arms, primary, earlier = ("bounded", "direct"), FINAL_SEEDS, AUDIT
    result = {}
    records = {
        **{s: audit_rows(s) for s in AUDIT},
        **{s: review(s) for s in SEEDS},
        **{s: reserve(s) for s in FINAL_SEEDS},
        **{s: examples("transfer", s, 48) for s in HISTORICAL},
    }
    for label, seeds in [("primary", primary), ("historical", earlier)]:
        reports = {}
        rows = [row for seed in seeds for row in records[seed]]
        outcomes = {}
        for name in ["base", "original", *(f"{arm}-{seed}" for arm in arms for seed in TRAIN)]:
            raw, counts = [], {}
            summary = (folder / f"fit-{name}.txt").read_text()
            for seed in seeds:
                outputs = json.loads((folder / name / f"{seed}.json").read_text())
                if kind in ("split", "followup") and name != "original":
                    labels = json.loads((folder / name / f"actions-{seed}.json").read_text())
                    assert assemble(records[seed], labels) == outputs
                counts[seed] = score(records[seed], outputs)
                assert f"RESULT {seed} {compact(counts[seed])}" in summary
                raw.extend(outputs)
            pairs = list(zip(rows, raw, strict=True))
            ok = [grade(r, x)["exact"] for r, x in pairs]
            outcomes[name] = [int(a and b) for a, b in zip(ok[::2], ok[1::2], strict=True)]
            by_skill = {}
            for skill in SKILLS:
                subset = [(r, x) for r, x in pairs if r["skill"] == skill]
                by_skill[skill] = score([r for r, _ in subset], [x for _, x in subset])
            reports[name] = {"total": score(rows, raw), "by_seed": counts, "by_skill": by_skill}
        for name, successes in outcomes.items():
            reports[name]["gained_vs_original"] = sum(
                a > b for a, b in zip(successes, outcomes["original"], strict=True)
            )
            reports[name]["lost_vs_original"] = sum(
                a < b for a, b in zip(successes, outcomes["original"], strict=True)
            )
        result[label] = reports
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["focus", "scope", "split", "followup"])
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    directory = args.folder or Path(__file__).parent / "evidence" / args.kind
    sys.stdout.write(json.dumps(experiment(directory, args.kind), indent=2) + "\n")
