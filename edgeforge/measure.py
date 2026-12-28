"""One clean worker per model, so allocator state does not carry over."""

import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil


def measure(path, data, device, iterations, threads):
    process = psutil.Process()
    start_rss = process.memory_info().rss
    peak = [start_rss]
    stop = threading.Event()

    def poll():
        while not stop.wait(0.003):
            peak[0] = max(peak[0], process.memory_info().rss)

    sampler = threading.Thread(target=poll, daemon=True)
    sampler.start()
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    provider = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}[device]
    if provider not in ort.get_available_providers():
        raise ValueError(f"{provider} unavailable")
    if device == "cuda":
        if sys.platform == "win32" and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session = ort.InferenceSession(str(path), options, providers=[provider])
    session.disable_fallback()
    if session.get_providers()[0] != provider:
        raise ValueError("Requested provider did not load")
    name = session.get_inputs()[0].name

    def classify(x):
        scores = session.run(None, {name: x})[0]
        if (
            scores.ndim != 2
            or scores.shape[0] != 1
            or scores.shape[1] < 2
            or not np.isfinite(scores).all()
        ):
            raise ValueError("Expected finite [1, classes] scores")
        return scores

    feeds = [{name: row[None]} for row in data["x_val"]]
    classes = classify(data["x_val"][:1]).shape[1]
    for i in range(40):
        session.run(None, feeds[i % len(feeds)])
    samples = []
    for i in range(iterations):
        feed = feeds[i % len(feeds)]
        tick = time.perf_counter_ns()
        session.run(None, feed)
        samples.append((time.perf_counter_ns() - tick) / 1e3)
    metrics = {}
    for part in ["val", "test"]:
        y = data["y_" + part]
        if y.min() < 0 or y.max() >= classes:
            raise ValueError("Class ID outside output range")
        pred = np.array([classify(row[None]).argmax() for row in data["x_" + part]])
        metrics[part] = 100 * float(np.mean(pred == y))
        metrics[part + "_correct"] = int(np.sum(pred == y))
        metrics[part + "_pred"] = pred.tolist()
    stop.set()
    sampler.join()
    peak_rss = max(peak[0], process.memory_info().rss)
    return dict(
        **metrics,
        p50=float(np.median(samples)),
        p95=float(np.percentile(samples, 95)),
        timings=samples,
        rss_mib=peak_rss / 2**20,
        delta_mib=(peak_rss - start_rss) / 2**20,
        provider=provider,
    )


if __name__ == "__main__":
    model, data, device, count, threads, out = sys.argv[1:]
    with np.load(data, allow_pickle=False) as batch:
        result = measure(Path(model), dict(batch), device, int(count), int(threads))
    Path(out).write_text(json.dumps(result))
