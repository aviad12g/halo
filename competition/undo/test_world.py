"""Independent oracle and grader acceptance tests."""

import json
import unittest
from pathlib import Path

from lessons import ARMS, SIZE, materialize
from world import SEEDS, compact, examples, grade, score


class WorldTest(unittest.TestCase):
    def test_counterfactuals(self):
        seen = set()
        for part, seed, count in [("lessons", 421, 2048), ("probe", 812, 120), *(("test", s, 48) for s in SEEDS)]:
            batch = examples(part, seed, count)
            self.assertEqual(score(batch, [compact(r["patch"]) for r in batch])["both"], count)
            for i, row in enumerate(batch):
                self.assertNotIn(row["prompt"], seen)
                seen.add(row["prompt"])
                self.assertFalse(grade(row, compact(batch[i ^ 1]["patch"]))["exact"])
                for field in row["current"]:
                    value = next(
                        (
                            v
                            for a, k, v in reversed(row["edits"])
                            if k == field and (a != "You" or field not in row["remove"])
                        ),
                        row["start"][field],
                    )
                    self.assertEqual(row["patch"].get(field, row["current"][field]), value)
                    self.assertEqual(field in row["patch"], value != row["current"][field])

    def test_frozen_splits(self):
        plans = json.loads((Path(__file__).parent / "evidence" / "plans.json").read_text())
        rows, allocation = materialize(plans)
        self.assertEqual(len(rows), len({r["prompt"] for r in rows.values()}))
        for arm in ARMS:
            self.assertEqual(len(set(allocation[arm])), SIZE * 2)
        held_out = [r for s in SEEDS for r in examples("test", s, 48)] + examples("probe", 812, 48)
        for field in ("domain", "prompt"):
            self.assertFalse({r[field] for r in held_out} & {r[field] for r in rows.values()})
        self.assertFalse({k for r in held_out for k in r["start"]} & {k for r in rows.values() for k in r["start"]})

    def test_overwrite(self):
        row = {"current": {"room": "C", "time": "11"}, "patch": {"time": "10"}}
        self.assertTrue(grade(row, '{"time":"10"}')["exact"])
        self.assertTrue(grade(row, '{"time":"10","room":"A"}')["collateral"])
        self.assertTrue(grade(row, '{"time":"10","room":"C"}')["excess"])
        for bad in ['{"time":"10","time":"10"}', '{"time":10}', "no", "[]", "null"]:
            self.assertTrue(grade(row, bad)["invalid"])


if __name__ == "__main__":
    unittest.main()
