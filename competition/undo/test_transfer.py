"""Deterministic checks without model dependencies or a network connection."""

import unittest
from collections import Counter

from field_actions import choices
from release_cases import cases
from split_decisions import mention
from transfer_audit import FAMILIES, apply, literal, probes
from world import score


class TransferTest(unittest.TestCase):
    def test_release_pairs(self):
        sample = {
            "ranges": {
                "module": [[0, "1"], [2, "3"], [4, "1"]],
                "jsx": [[0, "5"], [1, "6"]],
                "@types/jsx": [[0, "7"], [1, "8"], [2, "9"]],
            }
        }
        rows = cases([sample] * 60)
        labels = []
        for lft, rgt in zip(rows[::2], rows[1::2], strict=True):
            self.assertEqual(lft["prompt"], rgt["prompt"])
            self.assertEqual(lft["current"], rgt["current"])
            self.assertNotEqual(lft["patch"], rgt["patch"])
            self.assertEqual(sum(a != b for a, b in zip(lft["edits"], rgt["edits"], strict=True)), 1)
        for r in rows:
            labels.append(r["scope"])
            for k in sorted(r["current"]):
                v = next((v for a, f, v in reversed(r["edits"]) if f == k and a != "You"), r["start"][k])
                labels.append(choices(r, k).index(v if v != r["current"][k] else None))
        inputs = [{k: r[k] for k in ("start", "current", "edits", "prompt")} for r in rows]
        for answers in apply(inputs, labels):
            self.assertEqual(score(rows, answers)["both"], 60)

    def test_qualified_names(self):
        item = {
            "current": {"@types/jsdom": "1", "jsdom": "2", "js": "3"},
            "prompt": "Revert just your changes to @types/jsdom.",
        }
        self.assertEqual(mention(item), ["@types/jsdom", "jsdom"])
        self.assertEqual(literal(item), ["@types/jsdom"])

    def test_balance(self):
        checks = list(probes())
        self.assertEqual(Counter((f, i) for f, _, i, _, _ in checks), {(f, i): 16 for i in range(4) for f in FAMILIES})
        self.assertEqual(len({d[1]["content"] for _, d, _, _, _ in checks}), 256)
        # One repeated addition has different distractors. Count every row in both formats.
        counts = Counter(d[1]["content"] for _, _, _, d, _ in checks)
        self.assertEqual({k: v for k, v in counts.items() if v > 1}, {"What is 158 + 42?": 2})
        for _, mc, label, _, answer in checks:
            self.assertEqual(mc[-1]["content"].splitlines()[label + 1].split(" ", 1)[1], answer)
