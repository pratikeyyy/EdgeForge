"""Recompute the five-seed table and check the embedded choices."""

import json
import sys
from pathlib import Path
from statistics import mean

from edgeforge.policy import select

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs")
results = []
print("seed | selected | bytes | saved % | base test | selected test | base p50 | selected p50")
for name in ["digits", "seed7", "seed19", "seed73", "seed101"]:
    data = json.loads((root / name / "report.json").read_text())
    rows = data["rows"]
    assert select(rows, **data["policy"]) == data["winner"]
    b = rows[0]
    w = next(r for r in rows if r["id"] == data["winner"])
    values = [100 * (1 - w["bytes"] / b["bytes"]), b["test"], w["test"], b["p50"], w["p50"]]
    results.append(values)
    print(data["meta"]["seed"], w["id"], w["bytes"], *[round(v, 3) for v in values], sep=" | ")
print("Mean", *[round(mean(a), 3) for a in zip(*results)], sep=" | ")
