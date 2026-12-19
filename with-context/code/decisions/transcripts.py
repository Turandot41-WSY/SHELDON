"""Measure transcript agreement after classification without exposing answers at inference.

Call tree:
main()
|-- read_reference -> MUStARD++ KEY and SENTENCE only
+-- measure -> normalize -> word_edits -> aggregate totals by trace status
"""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path


def normalize(text):
    """Compare lower case words without apostrophes or punctuation."""
    return re.findall(r"[a-z0-9]+", text.lower().replace("'", "").replace("’", ""))


def word_edits(reference, observed):
    """Count word insertions, deletions and substitutions with unit costs.

    Processing flow:
    empty reference prefix -> extend one word at a time -> minimum edits for the entire line
    """
    previous = list(range(len(observed) + 1))
    for i, word in enumerate(reference, 1):
        current = [i]
        for j, candidate in enumerate(observed, 1):
            current.append(
                min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (word != candidate))
            )
        previous = current
    return previous[-1]


def read_reference(path):
    """Extract only clip keys and their reference sentences from the dataset.

    Processing flow:
    label file -> unique target keys -> reference words for scoring
    """
    words = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["KEY"]
            if key in words:
                raise ValueError(f"{key}: duplicate reference")
            words[key] = normalize(row["SENTENCE"])
    return words


def measure(rows, words):
    """Report exact and approximate matches over all requested keys.

    Processing flow:
    frozen output -> per clip word errors -> count matched and traceable rows
    """
    totals = Counter(total=0, exact=0, within_20_percent=0, traced_within_20_percent=0)
    for row in rows:
        totals["total"] += 1
        ref = words[row["key"]]
        found = normalize(row["target"])
        if not ref or not found:
            totals["unavailable"] += 1
            continue
        distance = word_edits(ref, found)
        totals["exact"] += distance == 0
        # The 20 percent tolerance is a project diagnostic, not a semantic check.
        if 5 * distance <= len(ref):
            totals["within_20_percent"] += 1
            totals["traced_within_20_percent"] += row["status"] == "traced"
    return dict(totals)


def main():
    """Compare a completed graph results table with local reference sentences.

    Processing flow:
    two CSV paths -> offline transcript comparison -> print counts
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()
    words = read_reference(args.labels)
    with args.results.open(encoding="utf-8-sig", newline="") as stream:
        print(json.dumps(measure(csv.DictReader(stream), words), indent=2))


if __name__ == "__main__":
    main()
