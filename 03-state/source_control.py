"""Recount the role-only control given AuthMem-Bench data/pairs/test.jsonl."""
from collections import Counter
import json
from pathlib import Path
import sys


def recount(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    def role(side):
        return side["messages"][side["focus"]["message_index"]]["role"]
    counts = Counter((role(r["non_authorizing"]), role(r["authorized"])) for r in rows)
    return dict(pairs=len(rows), unique_pairs=len({r["pair_id"] for r in rows}),
                bases=len({r["base_id"] for r in rows}),
                roles=[[a, b, n] for (a, b), n in sorted(counts.items())])


if __name__ == "__main__":
    print(json.dumps(recount(sys.argv[1]), indent=2))

