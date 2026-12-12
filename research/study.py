"""Reconstruct the ablation table from archived per-sample measurements."""

import json
from pathlib import Path
from statistics import mean

from adaptive import compare


def main():
    root = Path(__file__).resolve().parents[1]
    digits = {
        name: compare(root / "runs" / name)
        for name in ["digits", "seed7", "seed19", "seed73", "seed101"]
    }
    vision = compare(root / "research/results", True)
    for rule in ["point", "p90", "p95"]:
        rows = [x[rule] for x in digits.values()]
        print(
            rule,
            [r["winner"] for r in rows],
            mean(r["saved_pct"] for r in rows),
            mean(r["loss_test_pp"] for r in rows),
            sum(r["breach"] for r in rows),
            vision[rule]["winner"],
        )
    (root / "research/results/selection.json").write_text(
        json.dumps(dict(digits=digits, vision=vision), indent=2)
    )


if __name__ == "__main__":
    main()
