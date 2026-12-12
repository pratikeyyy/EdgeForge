from pathlib import Path

import pytest
from paired_report import errors, metric, report


def test_reversals():
    assert errors([1, 0], [1, 1], [0, 0]) == (1, 1)
    with pytest.raises(ValueError):
        errors([0], [], [1])
    with pytest.raises(ValueError):
        errors([0], [2], [1])


def test_telemetry():
    assert metric(None) == "N/A"
    assert metric(1.2345) == "1.234"
    for value in [0, -1, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            metric(value)


def test_archived_results():
    output = report(Path(__file__).parent / "results")
    assert "|mobile-int8|36 / 1|74 / 3|" in output
    assert "|resnet-int8|0 / 0|0 / 0|" in output
    assert "|vit-int8|0 / 0|3 / 0|" in output
    assert output.count("|N/A|N/A|") == 7
