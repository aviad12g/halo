"""Check the prompt boundary, action vocabulary, teacher allocations and evaluation split."""

import unittest
from collections import Counter

from field_actions import LETTERS, choices, decisions
from focus import AUDIT, PLANS, audit_rows, curricula, field_view, training_set
from world import SKILLS, compact, score


class FocusTest(unittest.TestCase):
    def test_curricula(self):
        pool, ids = curricula()
        counts = {}
        for method in PLANS:
            counts[method] = Counter(pool[k]["skill"] for k in ids[method])
            self.assertEqual(len(set(ids[method])), 2048)
            self.assertEqual(sum(1 for _ in training_set(method)), 6144)
        for skill in SKILLS:
            self.assertGreaterEqual(counts["bounded"][skill], int(0.75 * counts["direct"][skill]))
        self.assertGreater(counts["bounded"]["only"], counts["direct"]["only"])

    def test_fresh_decisions(self):
        pool, _ = curricula()
        fields = {k for row in pool.values() for k in row["start"]}
        seen = set()
        for seed in AUDIT:
            rows = audit_rows(seed)
            labels = []
            for row in rows:
                self.assertFalse(fields.intersection(row["current"]))
                self.assertNotIn(row["prompt"], seen)
                seen.add(row["prompt"])
                visible = {k: row[k] for k in ("start", "edits", "prompt", "current")}
                for k in sorted(row["current"]):
                    self.assertEqual(field_view(visible, k), field_view(row, k))
                    self.assertIn(row["prompt"].splitlines()[-1], compact(field_view(visible, k)))
                    self.assertLessEqual(len(choices(visible, k)), len(LETTERS))
                    labels.append(choices(visible, k).index(row["patch"].get(k)))
            self.assertEqual(score(rows, decisions(rows, labels))["both"], 96)
