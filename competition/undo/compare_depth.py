"""Offline replay of all recorded decisions and paired changes. No GPU required."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from evaluate_extended import suites
from split_decisions import assemble, queries
from transfer_audit import apply, read
from verify_edits import proposed_action
from world import grade, score

MODELS = ("base", "v2", *(f"{arm}-{seed}" for arm in ("suffix", "extended") for seed in (421, 725, 951)))


def counts(rows, outputs):
    result = score(rows, outputs)
    exact = [grade(row, patch)["exact"] for row, patch in zip(rows, outputs, strict=True)]
    paired = [a and b for a, b in zip(exact[::2], exact[1::2], strict=True)]
    assert sum(paired) == result["both"]
    return result, paired


def summary(root, snapshot, models=MODELS):
    tests = list(suites(snapshot))
    all_scores = {}
    solved = {}
    fold_sizes = Counter()
    for name, batch in tests:
        fold_sizes[name.split("-")[0]] += len(batch) // 2
    for model in models:
        stats = {}
        solved[model] = {k: [] for k in fold_sizes}
        aggregate = {k: Counter() for k in fold_sizes}
        for name, rows in tests:
            group = name.split("-")[0]
            visible = [{k: r[k] for k in ("prompt", "edits", "current", "start")} for r in rows]
            labels = json.loads((root / model / (name + ".json")).read_bytes())
            assert all(isinstance(a, int) and 0 <= a < n for a, (_, n) in zip(labels, queries(visible), strict=True))
            stride = len(visible[0]["start"]) + 1
            pure = assemble(visible, labels)
            comparison = [proposed_action(r, c) for r, c in zip(visible, labels[::stride], strict=True)]
            result, flags = counts(rows, pure)
            solved[model][group].extend(flags)
            replay_score = score(rows, comparison)
            result.update({f"replay_{k}": replay_score[k] for k in ("both", "exact", "collateral")})
            agreed = [grade(r, a) for r, a, b in zip(rows, pure, comparison, strict=True) if a == b]
            result.update(
                accepted=len(agreed),
                referred=len(rows) - len(agreed),
                accepted_exact=sum(g["exact"] for g in agreed),
                accepted_collateral=sum(g["collateral"] for g in agreed),
            )
            if group == "versions":
                changed, fixed_replay = apply(visible, labels)
                for key, out in (("literal", changed), ("literal_replay", fixed_replay)):
                    named = score(rows, out)
                    result.update({f"{key}_{k}": named[k] for k in ("both", "exact", "collateral")})
            aggregate[group].update(result)
            stats[name] = result
        all_scores[model] = {"by_batch": stats, "total": aggregate}
    changes = {}
    for src, dst in [
        ("v2", "extended-421"),
        ("base", "extended-421"),
        *((f"suffix-{s}", f"extended-{s}") for s in (421, 725, 951)),
    ]:
        if src not in models or dst not in models:
            continue
        table = {}
        for key, n in fold_sizes.items():
            outcomes = Counter(zip(solved[src][key], solved[dst][key], strict=True))
            table[key] = {
                "gained": outcomes[False, True],
                "lost": outcomes[True, False],
                "both_solve": outcomes[True, True],
                "both_miss": outcomes[False, False],
            }
            assert sum(table[key].values()) == n
        changes[f"{src}_to_{dst}"] = table
    return {"scores": all_scores, "paired_changes": changes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).parent / "evidence" / "depth")
    args = parser.parse_args()
    read(args.snapshot)
    sys.stdout.write(json.dumps(summary(args.root, args.snapshot), indent=2, sort_keys=True) + "\n")
