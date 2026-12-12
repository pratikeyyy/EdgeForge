from pathlib import Path

import pytest
from adaptive import compare, load_vision, paired_loss, select
from meter import energy_trial


def test_pairs():
    x = paired_loss([0, 0, 1, 1], [0, 1, 1, 1], [1, 0, 1, 1])
    assert (x["point"], x["lost"], x["fixed"]) == (0, 1, 1)
    assert x["p95"] > 0
    assert paired_loss([1], [0], [0])["p95"] == 0
    with pytest.raises(ValueError):
        paired_loss([1], [1, 2], [0])


def test_missing_and_measured():
    base = dict(id="ref", val_pred=[0, 1], bytes=12, energy_mj=3, p95_ms=2, vram_mib=6)
    tiny = dict(id="s", val_pred=[0, 1], bytes=4, p95_ms=1, energy_mj=None)

    def pick(**kw):
        return select([base, tiny], [0, 1], "ref", **kw)["winner"]

    assert pick() == "s"
    assert pick(goal="energy_mj") == "ref"
    assert pick(vram_mib=5) is None
    assert pick(energy_mj=2) is None
    assert pick(bytes=3) is None
    assert pick(p95_ms=1) == "s"
    with pytest.raises(ValueError):
        pick(drop=float("nan"))


def test_counter():
    clock = iter([0, 0, 1, 2, 3, 3])
    data = energy_trial(lambda k: None, iter([10, 3010]).__next__, 3, clock.__next__)
    assert data["calls"] == 3 and data["energy_mj"] == 1000 and data["board_watts"] == 1
    with pytest.raises(RuntimeError):
        energy_trial(lambda k: None, lambda: 0, 1, iter([0, 0, 1, 1]).__next__)


def test_published_digits():
    root = Path(__file__).resolve().parents[1] / "runs"
    runs = [compare(root / p) for p in ["digits", "seed7", "seed19", "seed73", "seed101"]]
    assert [sum(r[k]["breach"] for r in runs) for k in ["point", "p90", "p95"]] == [2, 1, 0]


def test_vision_integrity():
    folder = Path(__file__).parent / "results"
    rows, v, t, ref = load_vision(folder)
    assert (len(rows), len(v), len(t)) == (7, 80, 153)
    for r in rows:
        for key, y in [("val", v), ("test", t)]:
            pred = r[key + "_pred"]
            assert (
                len(pred) == len(y) and sum(a == b for a, b in zip(pred, y)) == r[key + "_correct"]
            )
        assert len(r["times_ms"]) == 100
    assert select(rows, v, ref, goal="energy_mj")["winner"] is None
    assert select(rows, v, ref, goal="bytes")["winner"] == "resnet-int8"
