"""Frozen ImageNet feature extractors with a separately fitted binary head."""

import argparse
import copy
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from torch import nn
from torchvision import datasets, models

SPECS = {
    "mobile": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
    "resnet": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "vit": (models.vit_b_16, models.ViT_B_16_Weights.IMAGENET1K_V1),
}
DIGEST = "fbc41b31d544714d18dd1230b1e2b455e1557766e13e67f9f5a7a23af7c02209"


def setup(root):
    from zipfile import ZipFile

    from torchvision.datasets.utils import download_url

    root.mkdir(parents=True, exist_ok=True)
    path = root / "hymenoptera_data.zip"
    if not path.exists():
        download_url("https://download.pytorch.org/tutorial/hymenoptera_data.zip", str(root))
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected dataset archive")
    # Only extract the verified archive, without accepting extra local images.
    with ZipFile(path) as z:
        z.extractall(root)
    return root / "hymenoptera_data"


def read(root, transform):
    groups = []
    for part, expected in [("train", 244), ("val", 153)]:
        dataset = datasets.ImageFolder(root / part, transform=transform)
        assert len(dataset) == expected and dataset.classes == ["ants", "bees"]
        groups.append(
            (torch.stack([dataset[i][0] for i in range(len(dataset))]), np.array(dataset.targets))
        )
    (x, y), (xt, yt) = groups
    a, b = train_test_split(np.arange(len(y)), test_size=80, random_state=42, stratify=y)
    return x[a], y[a], x[b], y[b], xt, yt


def fit(name, model, x, y):
    if name == "resnet":
        owner, key = model, "fc"
    elif name == "mobile":
        owner, key = model.classifier, "3"
    else:
        owner, key = model.heads, "head"
    setattr(owner, key, nn.Identity())
    with torch.no_grad():
        features = torch.cat([model(batch) for batch in x.split(8)]).numpy()
    with threadpool_limits(limits=1):
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(features, y)
    head = nn.Linear(features.shape[1], 2)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
        head.weight[1].copy_(torch.from_numpy(lr.coef_[0]))
        head.bias[1] = float(lr.intercept_[0])
    setattr(owner, key, head)
    model.eval()


def compress(name, model, x):
    from torch.ao.quantization import get_default_qconfig_mapping, quantize_dynamic
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

    if name in ("vit", "linear8"):
        return quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
    qconfig = get_default_qconfig_mapping("x86")
    prepared = prepare_fx(copy.deepcopy(model), qconfig, (x[:1],))
    with torch.no_grad():
        for batch in x[:64].split(8):
            prepared(batch)
    return convert_fx(prepared).eval()


def predictions(model, x):
    with torch.inference_mode():
        scores = torch.cat([model(b) for b in x.split(8)])
        assert torch.isfinite(scores).all()
        return scores.argmax(1).tolist()


def evaluate(name, model, xv, yv, xt, yt, out, device, count, variant, keep):
    model.eval()
    label = name + "-" + variant
    path = out / (label + ".pt")
    if path.exists():
        raise FileExistsError(path)
    torch.save(model.state_dict(), path)
    size = path.stat().st_size
    if not keep:
        path.unlink()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    model = model.to(device)
    if variant == "fp16":
        model = model.half()
        xv = xv.half()
        xt = xt.half()
    xv = xv.to(device)
    xt = xt.to(device)
    pv = predictions(model, xv)
    pt = predictions(model, xt)

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    def infer(i):
        k = i % len(xv)
        model(xv[k : k + 1])
        sync()

    samples = []
    with torch.inference_mode():
        for i in range(12):
            infer(i)
        for i in range(count):
            t = time.perf_counter_ns()
            infer(i)
            samples.append((time.perf_counter_ns() - t) / 1e6)
        telemetry = {}
        if device == "cuda":
            from meter import gpu_energy

            telemetry = gpu_energy(infer)
            telemetry["vram_mib"] = torch.cuda.max_memory_allocated() / 2**20
    result = dict(
        **telemetry,
        id=label,
        bytes=size,
        val_pred=pv,
        test_pred=pt,
        val_correct=int(np.sum(yv == pv)),
        test_correct=int(np.sum(yt == pt)),
        times_ms=samples,
        p50_ms=float(np.median(samples)),
        p95_ms=float(np.percentile(samples, 95)),
    )
    print(label, size, result["val_correct"], result["test_correct"], result["p50_ms"], flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("vision-cache"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", choices=list(SPECS), required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument(
        "--keep", action="store_true", help="Retain state dictionaries for local analysis"
    )
    a = p.parse_args()
    if a.count < 20 or a.threads < 1:
        p.error("Use at least 20 iterations and a positive thread count")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    torch.manual_seed(42)
    torch.set_num_threads(a.threads)
    torch.backends.mha.set_fastpath_enabled(False)
    a.out.mkdir(exist_ok=True, parents=True)
    dest = a.out / (a.model + ".json")
    if dest.exists():
        p.error("Use a new output directory")
    factory, weights = SPECS[a.model]
    x, y, xv, yv, xt, yt = read(setup(a.data), weights.transforms())
    model = factory(weights=weights).eval()
    fit(a.model, model, x, y)
    results = dict(
        torch=str(torch.__version__),
        torchvision=str(torchvision.__version__),
        python=platform.python_version(),
        threads=a.threads,
        device=a.device,
        weights=weights.url,
        train=len(y),
        val_labels=yv.tolist(),
        test_labels=yt.tolist(),
        rows=[],
    )
    variants = ["fp32", "int8" if a.device == "cpu" else "fp16"]
    if a.device == "cuda":
        results["gpu"] = torch.cuda.get_device_name()
        results["cuda"] = torch.version.cuda
        results["total_vram_mib"] = torch.cuda.get_device_properties(0).total_memory / 2**20
    elif a.model == "mobile":
        variants.append("linear8")
    for variant in variants:
        candidate = compress(a.model, model, x) if variant == "int8" else model
        if variant == "linear8":
            candidate = compress("linear8", model, x)
        if variant == "fp16":
            candidate = candidate.half()
        results["rows"].append(
            evaluate(a.model, candidate, xv, yv, xt, yt, a.out, a.device, a.count, variant, a.keep)
        )
        (a.out / (a.model + ".partial")).write_text(json.dumps(results, indent=2))
    (a.out / (a.model + ".partial")).replace(dest)


if __name__ == "__main__":
    main()
