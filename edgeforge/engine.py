"""Build candidates, measure them in fresh processes and preserve the evidence."""

import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import psutil

from .policy import frontier, select


def sha(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def inspect_graph(path):
    model = onnx.load(path, load_external_data=False)
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in model.graph.initializer):
        raise ValueError("External weights unsupported. Export a single-file model.")
    onnx.checker.check_model(model)
    g = model.graph
    if (
        len(g.input) != 1
        or len(g.output) != 1
        or g.input[0].type.tensor_type.elem_type != onnx.TensorProto.FLOAT
    ):
        raise ValueError("Need one float32 input and one output")
    shape = [d.dim_value or None for d in g.input[0].type.tensor_type.shape.dim]
    return dict(
        shape=shape,
        input=g.input[0].name,
        operators=dict(Counter(n.op_type for n in g.node)),
        constants=sum(int(np.prod(t.dims)) for t in g.initializer),
    )


def validate(data, shape):
    for part in ("val", "test", "cal"):
        if part == "cal" and "x_cal" not in data:
            continue
        x = data["x_" + part]
        if (
            len(x) == 0
            or x.ndim != len(shape)
            or shape[0] not in (None, 1)
            or any(dim and dim != size for dim, size in zip(shape[1:], x.shape[1:]))
        ):
            raise ValueError(f"{part} input incompatible with {shape}, need batch-one support")
        if x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("Inputs must be finite float32 tensors")
        if part != "cal":
            y = data["y_" + part]
            if y.shape != (len(x),) or y.dtype.kind not in "iu":
                raise ValueError("Provide an integer label per sample")


def convert(source, target, mode, calibration):
    if mode == "fp16":
        from onnxruntime.transformers.float16 import convert_float_to_float16
        from onnxruntime.transformers.onnx_model import OnnxModel

        half = convert_float_to_float16(onnx.load(source), keep_io_types=True)
        # The converter can append input casts after their consumers.
        OnnxModel(half).topological_sort()
        onnx.checker.check_model(half)
        onnx.save(half, target)
        return
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )

    if mode == "int8":
        quantize_dynamic(
            str(source),
            str(target),
            op_types_to_quantize=["MatMul", "Gemm"],
            per_channel=True,
            weight_type=QuantType.QInt8,
        )
    else:
        name = inspect_graph(source)["input"]

        class Reader(CalibrationDataReader):
            def __init__(self):
                self.rows = iter(calibration[:256])

            def get_next(self):
                row = next(self.rows, None)
                return None if row is None else {name: row[None]}

        quantize_static(
            str(source),
            str(target),
            Reader(),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
        )
    ops = inspect_graph(target)["operators"]
    if not any(k in ops for k in ["MatMulInteger", "QuantizeLinear", "DynamicQuantizeLinear"]):
        raise ValueError("No supported operators were quantized")


def system_info():
    cpu = platform.processor()
    if sys.platform == "linux":
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    gpu = None
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            timeout=5,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return dict(
        cpu=cpu or platform.machine(),
        gpu=gpu,
        cores=os.cpu_count(),
        ram_gib=round(psutil.virtual_memory().total / 2**30, 2),
        os=platform.system(),
        python=platform.python_version(),
        onnx=onnx.__version__,
        runtime=ort.__version__,
        numpy=np.__version__,
        providers=ort.get_available_providers(),
    )


def run(
    out,
    model=None,
    data=None,
    device="cpu",
    seed=42,
    iterations=1000,
    threads=1,
    objective="size",
    drop=1.0,
    max_kib=None,
    max_us=None,
):
    """Runs in a fresh directory. Supply model and data together for a custom classifier."""
    if bool(model) != bool(data):
        raise ValueError("Supply both model and data")
    if device not in ("cpu", "cuda") or iterations < 20 or threads < 1:
        raise ValueError("Choose cpu/cuda, >=20 iterations and >=1 thread")
    if device == "cuda" and "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError(
            "CUDAExecutionProvider missing. Install the GPU runtime and its CUDA dependencies."
        )
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    folder = out / "models"
    folder.mkdir()
    base = folder / "baseline.onnx"
    if model:
        shutil.copyfile(model, base)
        with np.load(data, allow_pickle=False) as archive:
            arrays = {
                k: archive[k]
                for k in ("x_val", "y_val", "x_test", "y_test", "x_cal")
                if k in archive
            }
        meta = dict(dataset="Custom classifier", data_sha256=sha(data))
    else:
        from .training import prepare

        arrays, meta = prepare(folder, seed)
    validate(arrays, inspect_graph(base)["shape"])
    meta.update(
        seed=seed,
        val_n=len(arrays["y_val"]),
        test_n=len(arrays["y_test"]),
        device=device,
        threads=threads,
        iterations=iterations,
        cal_n=min(256, len(arrays.get("x_cal", []))),
        hardware=system_info(),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    rows, errors = [], []
    with tempfile.TemporaryDirectory() as temp:
        inputs = Path(temp) / "input.npz"
        np.savez(inputs, **{k: v for k, v in arrays.items() if k != "x_cal"})
        result = Path(temp) / "metrics.json"
        sources = sorted(folder.glob("*.onnx"))
        modes = ["fp16"] if device == "cuda" else ["int8"]
        for src in sources:
            variants = ["original"] + modes
            if device == "cpu" and src == base and "x_cal" in arrays:
                variants.append("static")
            for mode in variants:
                path = src if mode == "original" else src.with_stem(src.stem + "-" + mode)
                print(f"Measuring {path.stem}", flush=True)
                try:
                    if mode != "original":
                        convert(src, path, mode, arrays.get("x_cal"))
                    graph = inspect_graph(path)
                    proc = subprocess.run(
                        [
                            sys.executable,
                            str(Path(__file__).with_name("measure.py")),
                            str(path),
                            str(inputs),
                            device,
                            str(iterations),
                            str(threads),
                            str(result),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=600,
                    )
                    if proc.returncode:
                        raise RuntimeError(
                            proc.stderr.strip()[-600:] or f"Worker exit {proc.returncode}"
                        )
                    metrics = json.loads(result.read_text())
                    timings = metrics.pop("timings")
                    (out / (path.stem + ".json")).write_text(
                        json.dumps(
                            dict(
                                timings_us=timings,
                                test_pred=metrics.pop("test_pred"),
                                val_pred=metrics.pop("val_pred"),
                            )
                        )
                    )
                    rows.append(
                        dict(
                            id=path.stem,
                            bytes=path.stat().st_size,
                            sha256=sha(path),
                            graph=graph,
                            **metrics,
                        )
                    )
                except Exception as exc:
                    if path == base:
                        raise
                    errors.append(dict(id=path.stem, error=str(exc)))
                    path.unlink(missing_ok=True)
    budgets = dict(objective=objective, drop=drop, max_kib=max_kib, max_us=max_us)
    winner = select(rows, **budgets)
    if winner:
        shutil.copyfile(folder / (winner + ".onnx"), out / "selected.onnx")
    report = dict(
        meta=meta, rows=rows, policy=budgets, winner=winner, frontier=frontier(rows), errors=errors
    )
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    with (out / "comparison.csv").open("w", newline="") as handle:
        csvout = csv.DictWriter(handle, [k for k in rows[0] if k != "graph"], extrasaction="ignore")
        csvout.writeheader()
        csvout.writerows(rows)
    from .render import render

    render(out, report, embed=not model)
    return report
