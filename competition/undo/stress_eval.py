"""Evaluate untouched synthetic edit histories with an independently selected adapter."""

import argparse
import json
import sys
from pathlib import Path

from evaluate import BASE, load_model
from field_actions import question
from focus import field_view
from select_actions import classify_actions, predict
from split_decisions import assemble, queries
from stress import SEEDS, challenge
from world import compact, score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=BASE)
    parser.add_argument("--view", choices=["original", "split", "field"], default="split")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    engine = load_model(adapter=args.model)
    if args.save:
        args.save.mkdir(exist_ok=True, parents=True)
    for seed in SEEDS:
        batch = challenge(seed)
        visible = [{k: row[k] for k in ("prompt", "start", "edits", "current")} for row in batch]
        if args.view == "split":
            answers = classify_actions(engine, list(queries(visible)), 32)
            out = assemble(visible, answers)
            if args.save:
                (args.save / f"actions-{seed}.json").write_text(json.dumps(answers))
        else:
            out = predict(engine, visible, render=question if args.view == "original" else field_view)
        if args.save:
            (args.save / f"{seed}.json").write_text(json.dumps(out))
        sys.stdout.write(f"STRESS {seed} {compact(score(batch, out))}\n")


if __name__ == "__main__":
    main()
