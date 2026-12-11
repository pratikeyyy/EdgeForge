import pytest

from edgeforge.policy import frontier, select


def candidates():
    return [
        dict(id=i, val=v, bytes=b, p95=latency, test=100 - v)
        for i, v, b, latency in [
            ("baseline", 95, 2048, 11),
            ("fast", 94, 1700, 2),
            ("tiny", 94.5, 1024, 9),
            ("bad", 90, 1400, 13),
        ]
    ]


def test_objectives():
    r = candidates()
    assert select(r) == "tiny"
    assert select(r, "speed") == "fast"
    assert select(r, "accuracy") == "baseline"
    assert select(r, drop=0) == "baseline"
    assert select(r, max_kib=1, max_us=9) == "tiny"
    assert select(r, max_kib=0.99) is None
    assert select(r, max_us=1) is None


def test_frontier():
    assert frontier(candidates()) == ["baseline", "fast", "tiny"]


def test_test_accuracy_is_never_used():
    r = candidates()
    for candidate in r:
        candidate.pop("test")
    assert select(r) == "tiny"
    assert select(list(reversed(r))) == "tiny"


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf")])
def test_invalid(bad):
    with pytest.raises(ValueError):
        select(candidates(), drop=bad)
