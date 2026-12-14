"""Look for near copies using Jaccard similarity between casefolded four-token sets, user text only."""

import json
import sys
from collections import Counter, defaultdict

from extended import SEEDS, fresh, lessons
from split_decisions import queries


def shingles(text):
    tokens = text.casefold().split()
    return {tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)}


def compare():
    training = {item["messages"][1]["content"] for item in lessons()}
    evaluation = {messages[1]["content"] for seed in SEEDS for messages, _ in queries(fresh(seed))}
    index = defaultdict(list)
    sizes = []
    for i, text in enumerate(sorted(training)):
        grams = shingles(text)
        sizes.append(len(grams))
        for g in grams:
            index[g].append(i)
    matches = []
    for text in sorted(evaluation):
        grams = shingles(text)
        counts = Counter(i for g in grams for i in index[g])
        matches.append(max((n / (len(grams) + sizes[i] - n) for i, n in counts.items()), default=0.0))
    return {
        "unique_train": len(training),
        "unique_eval": len(evaluation),
        "exact": len(training & evaluation),
        "max_jaccard": max(matches),
        "at_least_0.8": sum(x >= 0.8 for x in matches),
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(compare(), indent=2) + "\n")
