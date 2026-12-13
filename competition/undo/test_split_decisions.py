"""Verify the inference boundary, the replay composition, and exact separation of prompt sets."""

import unittest

from split_decisions import PLANS, SEEDS, assemble, queries, reserve, supervision, training_rows
from world import compact, score


class TestSplitDecisions(unittest.TestCase):
    def test_inputs(self):
        heldout = set()
        for seed in SEEDS:
            rows = reserve(seed)
            visible = [{k: r[k] for k in ("current", "prompt", "edits", "start")} for r in rows]
            self.assertEqual(list(queries(visible)), list(queries(rows)))
            answers = [a for r in rows for a in supervision(r, r["patch"])]
            self.assertEqual(score(rows, assemble(visible, answers))["both"], 96)
            heldout.update(compact(d) for d, _ in queries(visible))
        for arm in PLANS:
            train = list(training_rows(arm))
            self.assertEqual(len(train), 8192)
            self.assertFalse(heldout.intersection(compact(t["messages"][:-1]) for t in train))
