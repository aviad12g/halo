"""Fixed-strength sensitivity check. One scale for every prompt within a run."""

import argparse
import gc
import json
import shutil
import sys
import tempfile
from pathlib import Path

from extended import fresh
from split_decisions import assemble, queries
from transfer_audit import probes
from world import compact, score

MODEL = "AviadCoh/keep-their-edits-v3"
REVISION = "804dc63180183ae17c0920ad6e991b81cb7ceb6d"
LEVELS = (0, 16, 12, 8)
DEV = (47837, 48817)
CHECK = (52009, 54413)
# Compare two fixed lower strengths with the published alpha 16. No fitting on the evaluation records.


def artifact(path, alpha):
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    assert alpha in LEVELS[1:]
    src = Path(
        snapshot_download(
            MODEL, revision=REVISION, allow_patterns=["adapter_config.json", "adapter_model.safetensors"]
        )
    )
    path.mkdir(exist_ok=False, parents=True)
    cfg = json.loads((src / "adapter_config.json").read_text())
    assert cfg["lora_alpha"] == 16 and cfg["r"] == 8 and not cfg["use_rslora"]
    cfg["lora_alpha"] = alpha
    (path / "adapter_config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(src / "adapter_model.safetensors", path / "adapter_model.safetensors")


def measure(rows, checks, alpha):
    import torch  # noqa: PLC0415
    from evaluate import generate, load_model  # noqa: PLC0415
    from select_actions import classify_actions  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as t:
        folder = Path(t) / "adapter"
        if alpha:
            artifact(folder, alpha)
        engine = load_model(adapter=str(folder) if alpha else None)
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
    task_seed, general_seed = DEV if confirm is None else CHECK
    rows = fresh(task_seed)
    checks = list(probes(general_seed))
    masked = [{k: r[k] for k in ("start", "current", "edits", "prompt")} for r in rows]
    levels = LEVELS if confirm is None else (0, 16, confirm)
    if run:
        dest.mkdir(parents=True, exist_ok=False)
    summary = {}
    for alpha in levels:
        target = dest / f"alpha-{alpha}.json"
        if run:
            target.write_text(compact(measure(masked, checks, alpha)) + "\n")
        data = json.loads(target.read_text())
        assert all(0 <= v < n for v, (_, n) in zip(data["actions"], queries(masked), strict=True))
        stats = score(rows, assemble(masked, data["actions"]))
        stats["mc"] = sum(a == i for a, (_, _, i, _, _) in zip(data["mc"], checks, strict=True))
        stats["free"] = sum(a == s for a, (_, _, _, _, s) in zip(data["free"], checks, strict=True))
        summary[alpha] = stats
        sys.stdout.write(f"ALPHA {alpha} {compact(stats)}\n")
    return summary


def eligible(s):
    # Keep undo performance and reduce the measured free-answer loss by at least 13/256.
    return [
        i
        for i in (12, 8)
        if s[i]["both"] >= s[16]["both"] - 2
        and s[i]["collateral"] <= s[16]["collateral"] + 2
        and s[i]["free"] >= s[16]["free"] + 13
        and s[i]["mc"] >= s[16]["mc"] - 5
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--run", action="store_true")
    p.add_argument("--confirm", type=int, choices=(8, 12))
    args = p.parse_args()
    scores = assess(args.folder, args.run, args.confirm)
    if args.confirm is None:
        sys.stdout.write(f"Eligible for a new comparison: {eligible(scores)}\n")
