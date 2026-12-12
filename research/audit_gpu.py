"""Audit archived GPU results with Python and NumPy, without rerunning inference."""
import json
from pathlib import Path
from statistics import median

import numpy as np
from adaptive import load_vision, select
from paired_report import report


def audit(folder):
    rows, val, test, ref = load_vision(folder)
    single = json.loads((folder / "single.json").read_text())
    choices = json.loads((folder / "choices.json").read_text())
    assert len(rows) == len(single) == 6 and len(val) == 80 and len(test) == 153
    for row in rows:
        one = single[row["id"]]
        for part, labels in (("test", test), ("val", val)):
            pred = row[part + "_pred"]
            alt = one[part + "_pred"]
            assert len(pred) == len(alt) == len(labels)
            assert set(pred + alt) <= {0, 1}
            assert np.sum(np.equal(pred, labels)) == row[part + "_correct"]
            assert np.sum(np.not_equal(pred, alt)) == one[part + "_changes"]
        times = row["times_ms"]
        assert len(times) == 300 and all(0 < t < float("inf") for t in times)
        for q in (50, 95):
            assert np.isclose(np.percentile(times, q), row[f"p{q}_ms"])
        trials = row["energy_trials"]
        assert len(trials) == 3
        for t in trials:
            assert t["interval_s"] >= 3 and t["calls"] > 0 and t["energy_mj"] > 0
            assert np.isclose(
                t["energy_mj"] * t["calls"], t["board_watts"] * t["interval_s"] * 1000
            )
        assert median(t["energy_mj"] for t in trials) == row["energy_mj"]
        assert 0 < one["weights_mib"] <= one["peak_mib"] <= one["reserved_mib"]
        print(row["id"], row["test_correct"], round(row["energy_mj"], 2))
    for goal in ("bytes", "p95_ms", "energy_mj", "vram_mib"):
        assert choices[goal] == select(rows, val, ref, goal=goal)
        print(goal, choices[goal]["winner"])
    assert report(folder) == (folder / "comparison.md").read_text(encoding="utf-8")


if __name__ == "__main__":
    audit(Path(__file__).with_name("rtx3050a"))
