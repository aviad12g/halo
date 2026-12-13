"""Evaluate one model on fresh domains. Preserve both predictions for each counterfactual pair."""

import argparse
import json
import sys
from pathlib import Path

from evaluate import BASE, load_model
from field_actions import question
from focus import AUDIT, audit_rows
from select_actions import classify_actions, predict
from split_decisions import SEEDS, assemble, queries, reserve
from world import compact, score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=BASE)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--original", action="store_true", help="Use the original whole-record prompt.")
    parser.add_argument(
        "--historical", action="store_true", help="Include the earlier audit set as a secondary check."
    )
    args = parser.parse_args()
    if args.save:
        args.save.mkdir(exist_ok=True, parents=True)
    engine = load_model(adapter=args.model)
    batches = [(seed, reserve(seed)) for seed in (args.seed or SEEDS)]
    if args.historical:
        batches.extend((s, audit_rows(s)) for s in AUDIT)
    totals = []
    for seed, rows in batches:
        if args.original:
            outputs = predict(engine, rows, render=question)
        else:
            labels = classify_actions(engine, list(queries(rows)), 32)
            outputs = assemble(rows, labels)
            if args.save:
                (args.save / f"actions-{seed}.json").write_text(json.dumps(labels))
        if args.save:
            (args.save / f"{seed}.json").write_text(json.dumps(outputs))
        summary = score(rows, outputs)
        sys.stdout.write(f"RESULT {seed} {compact(summary)}\n")
        totals.append(summary)
    primary = totals[: len(args.seed or SEEDS)]
    sys.stdout.write(f"PAIRED {sum(s['both'] for s in primary)} / {sum(s['pairs'] for s in primary)}\n")


if __name__ == "__main__":
    main()
