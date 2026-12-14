"""Localize loss of free-response accuracy by changing one attention block at a time."""

import argparse
import gc
import json
import sys
import tempfile
from pathlib import Path

from extended import fresh
from scale_check import DEV, artifact
from split_decisions import assemble, queries
from transfer_audit import probes
from world import compact, score

BLOCKS = (12, 17, 24, 32)
CANDIDATES = tuple(f"{layer}-{pct}" for layer in BLOCKS for pct in (50, 0))
HOLDOUT = ((52009, 54413), (53047, 54851), (53923, 56479))


def variant(path, name):
    """Use the same weights for every request. Change the B factor of one LoRA block."""
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    artifact(path, 16)
    if name == "full":
        return
    assert name in CANDIDATES
    layer, pct = name.split("-")
    weights = path / "adapter_model.safetensors"
    state = load_file(weights)
    selected = [k for k in state if f".layers.{layer}." in k and k.endswith(".lora_B.weight")]
    assert len(selected) == 4 and len(state) == 32
    for key in selected:
        state[key] = state[key] * (int(pct) / 100)
    save_file(state, weights, metadata={"format": "pt"})


def measure(rows, checks, name):
    import torch  # noqa: PLC0415
    from evaluate import generate, load_model  # noqa: PLC0415
    from select_actions import classify_actions  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as t:
        folder = Path(t) / "adapter"
        if name != "base":
            variant(folder, name)
        engine = load_model(adapter=str(folder) if name != "base" else None)
        outputs = {
            "actions": classify_actions(engine, list(queries(rows)), 32),
            "mc": classify_actions(engine, [(q, 4) for _, q, _, _, _ in checks], 32),
            "free": generate(engine, [q for _, _, _, q, _ in checks], limit=16, batch=16),
        }
        del engine
        gc.collect()
        torch.cuda.empty_cache()
        return outputs


def assess(dest, run=False, confirm=None):
    names = ("base", "full", *CANDIDATES) if confirm is None else ("base", "full", confirm)
    seeds = (DEV,) if confirm is None else HOLDOUT
    rows = [r for a, _ in seeds for r in fresh(a)]
    checks = [q for _, b in seeds for q in probes(b)]
    visible = [{k: r[k] for k in ("start", "current", "edits", "prompt")} for r in rows]
    if run:
        dest.mkdir(exist_ok=False, parents=True)
    table = {}
    for name in names:
        file = dest / f"{name}.json"
        if run:
            file.write_text(compact(measure(visible, checks, name)) + "\n")
        pred = json.loads(file.read_text())
        assert all(0 <= a < n for a, (_, n) in zip(pred["actions"], queries(visible), strict=True))
        result = score(rows, assemble(visible, pred["actions"]))
        result["free"] = sum(a == s for a, (_, _, _, _, s) in zip(pred["free"], checks, strict=True))
        result["mc"] = sum(a == i for a, (_, _, i, _, _) in zip(pred["mc"], checks, strict=True))
        table[name] = result
        sys.stdout.write(f"BLOCK {name} {compact(result)}\n")
        sys.stdout.flush()
    return table


def qualified(table, batches=1):
    """Keep the previous whole-adapter screening rule, scaling its margins with sample size."""
    full = table["full"]
    return sorted(
        [
            name
            for name, s in table.items()
            if name in CANDIDATES
            and s["both"] >= full["both"] - 2 * batches
            and s["collateral"] <= full["collateral"] + 2 * batches
            and s["free"] >= full["free"] + 13 * batches
            and s["mc"] >= full["mc"] - 5 * batches
        ],
        key=lambda name: (-table[name]["free"], -table[name]["both"], table[name]["collateral"], name),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--confirm", choices=CANDIDATES)
    args = parser.parse_args()
    scores = assess(args.folder, args.run, args.confirm)
    eligible = qualified(scores, 3 if args.confirm else 1)
    sys.stdout.write(f"QUALIFIED {compact(eligible)}\n")
