"""Selection uses validation accuracy only. All objectives include the baseline."""

import math


def select(rows, objective="size", drop=1.0, max_kib=None, max_us=None):
    field = {"size": "bytes", "speed": "p95", "accuracy": "val"}[objective]
    if any(v is not None and (v < 0 or not math.isfinite(v)) for v in (drop, max_kib, max_us)):
        raise ValueError("Budgets must be finite and nonnegative")
    threshold = next(r["val"] for r in rows if r["id"] == "baseline") - drop
    allowed = [
        r
        for r in rows
        if r["val"] + 1e-10 >= threshold
        and (max_kib is None or r["bytes"] <= 1024 * max_kib)
        and (max_us is None or r["p95"] <= max_us)
    ]

    def key(r):
        primary = -r[field] if field == "val" else r[field]
        return primary, -r["val"], r["bytes"], r["p95"], r["id"]

    return min(allowed, key=key)["id"] if allowed else None


def frontier(rows):
    def dominates(a, b):
        x = (a["bytes"], a["p95"], -a["val"])
        y = (b["bytes"], b["p95"], -b["val"])
        return x != y and all(i <= j for i, j in zip(x, y))

    return [r["id"] for r in rows if not any(dominates(s, r) for s in rows)]
