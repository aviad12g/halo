"""Generate demonstrations once for the union of three allocations, before checking them with replay."""

import json
import sys

from curriculum import TEACHER
from evaluate import generate, load_model
from lessons import ROOT, build, materialize
from world import compact, messages

if __name__ == "__main__":
    plans = json.loads((ROOT / "plans.json").read_text())
    pool, _ = materialize(plans)
    engine = load_model(*TEACHER)
    predictions = {}
    keys = list(pool)
    for offset in range(0, len(keys), 256):
        part = keys[offset : offset + 256]
        answers = generate(engine, [messages(pool[k]) for k in part], limit=40, batch=64)
        predictions.update(zip(part, answers, strict=True))
        sys.stdout.write(f"Generated {len(predictions)}/{len(keys)} examples\n")
    (ROOT / "demonstrations.json").write_text(compact(predictions))
    build(plans, predictions, ROOT)
