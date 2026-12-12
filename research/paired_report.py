"""Compare variants within each architecture, without changing selection."""

import argparse
import json
import math
from pathlib import Path


def errors(labels, base, candidate):
    if not labels or len(labels) != len(base) or len(base) != len(candidate):
        raise ValueError("Expected aligned predictions")
    lost = fixed = 0
    for y, a, b in zip(labels, base, candidate):
        if any(x not in (0, 1) for x in (y, a, b)):
            raise ValueError("Expected binary predictions")
        lost += int(a == y != b)
        fixed += int(a != y == b)
    return lost, fixed


def metric(value):
    if value is None:
        return "N/A"
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Invalid measurement")
    return f"{value:.3f}"


def report(folder):
    lines = [
        "# Within-model comparisons",
        "",
        "Losses and fixes count changes from the same network in FP32. "
        "Each pair lists losses first. Speedup divides FP32 median time by variant median time. "
        "N/A means no measurement.",
        "",
    ]
    signature = None
    for model in ("mobile", "resnet", "vit"):
        d = json.loads((folder / (model + ".json")).read_text())
        key = tuple(
            d.get(k)
            for k in (
                "device",
                "gpu",
                "torch",
                "torchvision",
                "threads",
                "val_labels",
                "test_labels",
            )
        )
        if signature is None:
            signature = key
            lines.extend(
                [
                    f"Device | {d.get('gpu', d['device'])}",
                    "",
                    "|Variant|Validation lost / fixed|Test lost / fixed|Median ms|p95 ms|Speedup|Peak allocated MiB|Board mJ/call|",
                    "|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
        if key != signature:
            raise ValueError("Mixed runs")
        rows = d["rows"]
        base = rows[0]
        if base["id"] != model + "-fp32" or len(rows) < 2:
            raise ValueError("Incomplete experiment")
        for row in rows:
            fields = [row["id"]]
            for split in ("val", "test"):
                pred = split + "_pred"
                pair = errors(d[split + "_labels"], base[pred], row[pred])
                fields.append("%d / %d" % pair)
            fields.extend(
                [
                    metric(row["p50_ms"]),
                    metric(row["p95_ms"]),
                    metric(base["p50_ms"] / row["p50_ms"]) + "x",
                    metric(row.get("vram_mib")),
                    metric(row.get("energy_mj")),
                ]
            )
            lines.append("|" + "|".join(fields) + "|")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(report(parser.parse_args().folder), end="")
