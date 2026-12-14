"""End-to-end training/evaluation boundary and independent gold checks."""

import hashlib
import unittest

from extended import SEEDS, fresh, lessons
from split_decisions import assemble, queries, supervision
from world import compact, score


class ExtendedTest(unittest.TestCase):
    def test_fresh(self):
        training = lessons()
        train = {compact(r["messages"][:-1]) for r in training}
        digest = hashlib.sha256("".join(compact(t) + "\n" for t in training).encode()).hexdigest()
        self.assertEqual(digest, "fd937c7fc65df6850fb608e296a6688cb0815046629e0217aa45c4b50f2c9bf5")
        suffix = lessons(suffix=True)
        self.assertEqual(len(training), len(suffix))
        for left, right in zip(training, suffix, strict=True):
            if left != right:
                a, b = (r["messages"][1]["content"] for r in [left, right])

                def writes(text):
                    return [line.split(" (")[0] for line in text.splitlines() if " wrote " in line]

                self.assertEqual(writes(a)[-2:], writes(b))
        train.update(compact(r["messages"][:-1]) for r in suffix)
        seen = set()
        for seed in SEEDS:
            rows = fresh(seed)
            samples = [{k: r[k] for k in ("prompt", "current", "start", "edits")} for r in rows]
            self.assertFalse(train.intersection(compact(d) for d, _ in queries(samples)))
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual(a["current"], b["current"])
                self.assertEqual(a["edits"], b["edits"])
                self.assertNotEqual(a["patch"], b["patch"])
                self.assertNotEqual(a["prompt"], b["prompt"])
            for r in rows:
                expected = {}
                for k in r["remove"]:
                    val = next((v for a, f, v in reversed(r["edits"]) if a != "You" and f == k), r["start"][k])
                    if val != r["current"][k]:
                        expected[k] = val
                self.assertEqual(r["patch"], expected)
            seen.update(compact(r) for r in samples)
            oracle = assemble(samples, [a for r in rows for a in supervision(r, r["patch"])])
            self.assertEqual(score(rows, oracle)["both"], 64)
        self.assertEqual(len(seen), 384)
