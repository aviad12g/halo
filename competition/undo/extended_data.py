"""Materialize the supplemental public files. Run from a clean checkout with the registry snapshot."""

import argparse
import json
from pathlib import Path

from extended import SEEDS, fresh, lessons
from split_decisions import queries
from transfer_audit import probes, read
from world import compact, messages


def record(r, domain, skill, seed, i):
    log = "\n".join(f"{a} set {k} to {v}" for a, k, v in r["edits"])
    text = f"Shared {domain}\nStart {compact(r['start'])}\n{log}\nCurrent {compact(r['current'])}\n{r['prompt']}"
    history = messages({"prompt": text, "patch": r["patch"]}, answer=True)
    return {"id": f"{seed}-{i // 2:03}-{i % 2}", "seed": seed, "domain": domain, "skill": skill, "messages": history}


def build(folder, snapshot):
    data = [json.loads(s) for s in snapshot.read_bytes().splitlines()]
    rows, visible = read(snapshot)
    training = lessons()
    suffix = lessons(suffix=True)
    train = {compact(t["messages"][:-1]) for t in training + suffix}
    assert not train.intersection(compact(d) for d, _ in queries(visible))
    assert not train.intersection(compact(q) for _, a, _, b, _ in probes() for q in [a, b])
    package = [record(r, data[i // 2]["project"], "release values", 38033, i) for i, r in enumerate(rows)]
    mixed = []
    for seed in SEEDS:
        batch = fresh(seed)
        assert not train.intersection(compact(d) for d, _ in queries(batch))
        mixed.extend(record(r, r["domain"], r["skill"], seed, i) for i, r in enumerate(batch))
    general = [
        {"task": f, "options": a, "letter": "ABCD"[i], "generation": b, "answer": s} for f, a, i, b, s in probes()
    ]
    folder.mkdir(exist_ok=True, parents=True)
    for name, records in {
        "extended": training,
        "suffix": suffix,
        "versions": package,
        "mixed": mixed,
        "probes": general,
    }.items():
        (folder / (name + ".jsonl")).write_text("".join(compact(r) + "\n" for r in records))
    (folder / "npm-ranges.txt").write_bytes(snapshot.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.out, args.snapshot)
