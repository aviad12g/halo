"""Test supervision and input separation for the unseen four-field stress cases."""

import unittest

from split_decisions import PLANS, assemble, queries, supervision, training_rows
from stress import SEEDS, challenge
from world import compact, score


class TestStress(unittest.TestCase):
    def test_challenge(self):
        held = set()
        for seed in SEEDS:
            rows = challenge(seed)
            assert len(rows) == 128
            self.assertEqual(len({r["prompt"] for r in rows}), len(rows))
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual(a["edits"], b["edits"])
                self.assertEqual(a["current"], b["current"])
                self.assertNotEqual(a["patch"], b["patch"])
                self.assertEqual(len(a["edits"]), 16)
                self.assertEqual(len(a["current"]), 4)
                self.assertFalse(set(a["remove"]) & set(b["remove"]))
            visible = [{k: r[k] for k in ("start", "prompt", "current", "edits")} for r in rows]
            answers = [a for r in rows for a in supervision(r, r["patch"])]
            self.assertEqual(score(rows, assemble(visible, answers))["both"], 64)
            held.update(compact(d) for d, _ in queries(visible))
        for arm in PLANS:
            self.assertFalse(held.intersection(compact(t["messages"][:-1]) for t in training_rows(arm)))
