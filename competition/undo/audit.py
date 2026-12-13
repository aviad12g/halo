"""Evaluate one model on fresh domains. Preserve both predictions for each counterfactual pair."""

import argparse
import json
import sys
from pathlib import Path

from evaluate import BASE, load_model
from field_actions import question
from focus import AUDIT, audit_rows, field_view
from select_actions import TRANSFER_SEEDS, predict
from world import compact, examples, score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=BASE)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--original", action="store_true", help="Use the original whole-record prompt.")
    parser.add_argument(
        "--historical", action="store_true", help="Include the earlier transfer set as a secondary check."
    )
    args = parser.parse_args()
    if args.save:
        args.save.mkdir(exist_ok=True, parents=True)
    engine = load_model(adapter=args.model)
    batches = [(seed, audit_rows(seed)) for seed in (args.seed or AUDIT)]
    if args.historical:
        batches.extend((s, examples("transfer", s, 48)) for s in TRANSFER_SEEDS)
    totals = []
    for seed, rows in batches:
        outputs = predict(engine, rows, render=question if args.original else field_view)
        if args.save:
            (args.save / f"{seed}.json").write_text(json.dumps(outputs))
        summary = score(rows, outputs)
        sys.stdout.write(f"RESULT {seed} {compact(summary)}\n")
        totals.append(summary)
    primary = totals[: len(args.seed or AUDIT)]
    sys.stdout.write(f"PAIRED {sum(s['both'] for s in primary)} / {sum(s['pairs'] for s in primary)}\n")


if __name__ == "__main__":
    main()
