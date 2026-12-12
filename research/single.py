"""Measure single-image CUDA allocations separately from the full study."""
import argparse
import gc
import json
from pathlib import Path

import torch
from vision import SPECS, fit, read, setup


@torch.inference_mode()
def measure(model, xv, xt, dtype):
    gc.collect()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    model.to(device="cuda", dtype=dtype)
    weights = torch.cuda.memory_allocated()
    predictions = []
    for data in (xv, xt):
        values = []
        for image in data.split(1):
            scores = model(image.to(device="cuda", dtype=dtype))
            assert torch.isfinite(scores).all()
            values.append(scores.argmax(1).item())
            del scores
        predictions.append(values)
    result = dict(
        baseline_mib=baseline / 2**20,
        weights_mib=(weights - baseline) / 2**20,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        val_pred=predictions[0],
        test_pred=predictions[1],
    )
    model.cpu()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    report = {}
    for name, (factory, weights) in SPECS.items():
        run = json.loads((args.results / (name + ".json")).read_text())
        x, y, xv, yv, xt, yt = read(setup(Path("vision-cache")), weights.transforms())
        assert run["val_labels"] == yv.tolist() and run["test_labels"] == yt.tolist()
        model = factory(weights=weights).eval()
        fit(name, model, x, y)
        for row, dtype in zip(run["rows"], (torch.float32, torch.float16), strict=True):
            record = measure(model, xv, xt, dtype)
            for split in ("val", "test"):
                key = split + "_pred"
                record[split + "_changes"] = sum(
                    a != b for a, b in zip(record[key], row[key], strict=True)
                )
            report[row["id"]] = record
            print(row["id"], record["peak_mib"], record["test_changes"], flush=True)
        del model
    with (args.results / "single.json").open("x") as output:
        json.dump(report, output, indent=2)


if __name__ == "__main__":
    main()
