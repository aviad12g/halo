"""Score the permitted one-token edits. The classifier never sees a gold patch or deletion mask."""

import argparse
import json
import sys
from pathlib import Path

import torch
from evaluate import BASE, load_model
from field_actions import LETTERS, choices, decisions, probe, question
from world import compact, examples, score

TRANSFER_SEEDS = (4133, 5147, 6151)


@torch.inference_mode()
def classify_actions(engine, queries, batch):
    model, tok = engine
    ids = [tok.encode(x, add_special_tokens=False) for x in LETTERS]
    assert all(len(seq) == 1 for seq in ids)
    ids = [seq[0] for seq in ids]
    labels = []
    for begin in range(0, len(queries), batch):
        part = queries[begin : begin + batch]
        prompts = [
            tok.apply_chat_template(dialog, add_generation_prompt=True, tokenize=False, enable_thinking=False)
            for dialog, _ in part
        ]
        x = tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
        logits = model(**x, use_cache=False, logits_to_keep=1).logits[:, -1, ids].float().cpu()
        assert torch.isfinite(logits).all()
        labels.extend(int(v[:n].argmax()) for v, (_, n) in zip(logits, part, strict=True))
    return labels


def predict(engine, rows, batch=32, render=question):
    queries = [(render(row, k), len(choices(row, k))) for row in rows for k in sorted(row["current"])]
    return decisions(rows, classify_actions(engine, queries, batch))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=BASE)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    engine = load_model(adapter=args.model)
    reports = []
    if args.save:
        args.save.mkdir(exist_ok=True, parents=True)
    for seed in [1301] if args.probe else args.seed or TRANSFER_SEEDS:
        rows = probe() if args.probe else examples("transfer", seed, 48)
        outputs = predict(engine, rows)
        if args.save:
            (args.save / f"{seed}.json").write_text(json.dumps(outputs))
        summary = score(rows, outputs)
        sys.stdout.write(f"RESULT {seed} {compact(summary)}\n")
        reports.append(summary)
    rates = {
        k: sum(r[k] for r in reports) / sum(r[den] for r in reports)
        for k, den in [("both", "pairs"), ("exact", "cases"), ("collateral", "cases"), ("invalid", "cases")]
    }
    sys.stdout.write(f"MEAN {compact(rates)}\n")


if __name__ == "__main__":
    main()
