"""Deployment decisions from paired validation predictions and measured resources."""

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np


def paired_loss(labels, reference, predicted, draws=20000, seed=42):
    """Resample paired correctness changes using their exact three-bin histogram."""
    y, a, b = map(np.asarray, (labels, reference, predicted))
    if not len(y) or y.ndim != 1 or a.shape != y.shape or b.shape != y.shape:
        raise ValueError("Need aligned non-empty one-dimensional predictions")
    changes = (a == y).astype(int) - (b == y).astype(int)
    counts = np.bincount(changes + 1, minlength=3)
    sample = np.random.default_rng(seed).multinomial(len(y), counts / len(y), size=draws)
    loss = 100 * (sample[:, 2] - sample[:, 0]) / len(y)
    return dict(
        point=float(100 * changes.mean()),
        p90=float(np.quantile(loss, 0.9, method="higher")),
        p95=float(np.quantile(loss, 0.95, method="higher")),
        fixed=int(counts[0]),
        lost=int(counts[2]),
    )


def select(rows, labels, reference, rule="p95", drop=1.0, goal="bytes", **limits):
    allowed = {"bytes", "p95_ms", "energy_mj", "vram_mib", "rss_mib"}
    if goal not in allowed or rule not in ("point", "p90", "p95") or set(limits) - allowed:
        raise ValueError("Unknown goal, rule or limit")
    if drop is None or any(
        v is not None and (not math.isfinite(v) or v < 0) for v in [drop, *limits.values()]
    ):
        raise ValueError("Limits must be finite and nonnegative")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate identifier")
    ref = next(r for r in rows if r["id"] == reference)
    audit = []
    for r in rows:
        delta = paired_loss(labels, ref["val_pred"], r["val_pred"])
        reasons = []
        if delta[rule] > drop + 1e-10:
            reasons.append("accuracy")
        for k in sorted({goal} | {k for k, v in limits.items() if v is not None}):
            val = r.get(k)
            if val is None or not math.isfinite(val) or val < 0:
                reasons.append("unmeasured " + k)
            elif limits.get(k) is not None and val > limits[k]:
                reasons.append(k)
        audit.append(dict(id=r["id"], loss=delta, rejected=reasons, cost=r.get(goal)))
    ok = [x for x in audit if not x["rejected"]]
    chosen = (
        min(ok, key=lambda x: (x["cost"], x["loss"][rule], x["loss"]["point"], x["id"]))
        if ok
        else None
    )
    return dict(
        winner=chosen["id"] if chosen else None,
        rule=rule,
        goal=goal,
        limits=limits,
        drop=drop,
        audit=audit,
    )


def load_vision(folder):
    inputs = [json.loads((folder / f"{m}.json").read_text()) for m in ["mobile", "resnet", "vit"]]
    first = inputs[0]
    for d in inputs:
        if any(
            d[k] != first[k]
            for k in ["val_labels", "test_labels", "threads", "device", "torch", "torchvision"]
        ):
            raise ValueError("Incompatible experiment inputs")
    return (
        [r for d in inputs for r in d["rows"]],
        first["val_labels"],
        first["test_labels"],
        "resnet-fp32",
    )


def load_digits(folder):
    from sklearn.datasets import load_digits as digits
    from sklearn.model_selection import train_test_split

    d = json.loads((folder / "report.json").read_text())
    seed = d["meta"]["seed"]
    y = digits().target
    _, hold = train_test_split(np.arange(len(y)), test_size=0.4, random_state=seed, stratify=y)
    val, test = train_test_split(hold, test_size=0.5, random_state=seed, stratify=y[hold])
    for r in d["rows"]:
        log = json.loads((folder / (r["id"] + ".json")).read_text())
        r.update(val_pred=log["val_pred"], test_pred=log["test_pred"], p95_ms=r["p95"] / 1000)
        if (
            np.sum(y[val] == r["val_pred"]) != r["val_correct"]
            or np.sum(y[test] == r["test_pred"]) != r["test_correct"]
        ):
            raise ValueError("Prediction file and reference split disagree")
    return d["rows"], y[val], y[test], "baseline"


def compare(folder, vision=False):
    rows, y, yt, ref = (load_vision if vision else load_digits)(folder)
    by_id = {r["id"]: r for r in rows}
    result = {}
    for rule in ["point", "p90", "p95"]:
        choice = select(rows, y, ref, rule)
        chosen = by_id[choice["winner"]]
        baseline = by_id[ref]
        cost = 100 * (baseline["test_correct"] - chosen["test_correct"]) / len(yt)
        result[rule] = dict(
            **choice,
            loss_test_pp=cost,
            breach=cost > 1,
            saved_pct=100 * (1 - chosen["bytes"] / baseline["bytes"]),
        )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--vision", action="store_true")
    p.add_argument(
        "--goal", default="bytes", choices=["bytes", "p95_ms", "energy_mj", "vram_mib", "rss_mib"]
    )
    p.add_argument("--rule", default="p95", choices=["point", "p90", "p95"])
    p.add_argument("--drop", type=float, default=1)
    for field in ("bytes", "p95_ms", "energy_mj", "vram_mib", "rss_mib"):
        p.add_argument("--max-" + field.replace("_", "-"), type=float)
    p.add_argument("--export", type=Path)
    a = p.parse_args()
    rows, labels, _, ref = (load_vision if a.vision else load_digits)(a.folder)
    limits = {k[4:]: v for k, v in vars(a).items() if k.startswith("max_") and v is not None}
    choice = select(rows, labels, ref, a.rule, a.drop, a.goal, **limits)
    print(json.dumps(choice, indent=2))
    if a.export:
        if not choice["winner"]:
            p.error("No feasible candidate")
        source = (
            (a.folder / (choice["winner"] + ".pt"))
            if a.vision
            else a.folder / "models" / (choice["winner"] + ".onnx")
        )
        if not source.is_file():
            p.error("Run the vision experiments with --keep first")
        if a.export.suffix != source.suffix:
            p.error("Export must have the matching extension")
        with source.open("rb") as s, a.export.open("xb") as dest:
            shutil.copyfileobj(s, dest)


if __name__ == "__main__":
    main()
