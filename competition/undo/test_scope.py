"""The model receives only visible text and past values. New field names separate review from training."""

import unittest

from field_actions import choices, decisions
from focus import training_set
from scope import ARMS, SEEDS, prompt, review, training_rows
from world import SCHEMAS, compact, score


class ScopeTest(unittest.TestCase):
    def test_matched_training(self):
        target = [r["messages"][-1] for _, _, r in training_set("bounded")]
        self.assertEqual(len(target), 6144)
        held = {compact(prompt(r, k)) for s in SEEDS for r in review(s) for k in r["current"]}
        for arm in ARMS:
            records = list(training_rows(arm))
            self.assertEqual([r["messages"][-1] for r in records], target)
            self.assertFalse(held.intersection(compact(r["messages"][:-1]) for r in records))

    def test_new_schemas(self):
        earlier = {k for s, domains in SCHEMAS.items() if s != "review" for schema in domains.values() for k in schema}
        seen = set()
        for seed in SEEDS:
            rows = review(seed)
            gold = []
            for row in rows:
                visible = {k: row[k] for k in ("start", "edits", "prompt", "current")}
                self.assertNotIn(row["prompt"], seen)
                seen.add(row["prompt"])
                for field in sorted(row["current"]):
                    self.assertNotIn(field, earlier)
                    self.assertEqual(prompt(visible, field), prompt(row, field))
                    gold.append(choices(visible, field).index(row["patch"].get(field)))
            self.assertEqual(score(rows, decisions(rows, gold))["both"], 96)
