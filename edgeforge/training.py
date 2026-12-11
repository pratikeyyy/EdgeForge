"""Small, deterministic neural network experiments on the UCI digits data."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from onnx import TensorProto, checker, numpy_helper, save
from onnx import helper as h
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn


def network(a, b):
    return nn.Sequential(nn.Linear(64, a), nn.ReLU(), nn.Linear(a, b), nn.ReLU(), nn.Linear(b, 10))


def fit(model, x, y, epochs, lr, seed, teacher=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.001)
    generator = torch.Generator().manual_seed(seed)
    temperature = 3.0
    if teacher is not None:
        with torch.no_grad():
            soft = F.softmax(teacher(x) / temperature, dim=1)
    for _ in range(epochs):
        for idx in torch.randperm(len(y), generator=generator).split(96):
            pred = model(x[idx])
            loss = F.cross_entropy(pred, y[idx])
            if teacher is not None:
                kl = F.kl_div(
                    F.log_softmax(pred / temperature, dim=1), soft[idx], reduction="batchmean"
                )
                loss = 0.35 * loss + 0.65 * temperature**2 * kl
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


@torch.no_grad()
def prune(model, x, fraction):
    """Rank neurons by mean activation times downstream weight norm, then slice both axes."""
    hidden1 = model[:2](x)
    hidden2 = model[2:4](hidden1)

    def keep(activation, layer):
        score = activation.mean(0) * layer.weight.norm(dim=0)
        return score.topk(int(len(score) * fraction)).indices

    i = keep(hidden1, model[2])
    j = keep(hidden2, model[4])
    smaller = network(len(i), len(j))
    for n, rows, cols in [(0, i, slice(None)), (2, j, i), (4, slice(None), j)]:
        smaller[n].weight.copy_(model[n].weight[rows][:, cols])
        smaller[n].bias.copy_(model[n].bias[rows])
    return smaller


def export(model, path, check_input):
    """Explicit MatMul + Add graph so dynamic quantization can see every layer."""
    import onnxruntime as ort

    nodes, tensors = [], []
    source = "features"
    for idx in [0, 2, 4]:
        w, b = f"W{idx}", f"b{idx}"
        tensors += [
            numpy_helper.from_array(model[idx].weight.detach().numpy().T.copy(), w),
            numpy_helper.from_array(model[idx].bias.detach().numpy(), b),
        ]
        target = f"h{idx}" if idx != 4 else "logits"
        nodes.append(h.make_node("MatMul", [source, w], [w + "x"], name="linear" + str(idx)))
        nodes.append(h.make_node("Add", [w + "x", b], [target], name="bias" + str(idx)))
        source = target + "relu"
        if idx != 4:
            nodes.append(h.make_node("Relu", [target], [source], name=source))

    def info(name, width):
        return h.make_tensor_value_info(name, TensorProto.FLOAT, ["N", width])

    graph = h.make_graph(nodes, path.stem, [info("features", 64)], [info("logits", 10)], tensors)
    proto = h.make_model(
        graph, producer_name="EdgeForge", opset_imports=[h.make_opsetid("", 17)], ir_version=9
    )
    checker.check_model(proto)
    save(proto, path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    out = session.run(None, {"features": check_input.numpy()})[0]
    np.testing.assert_allclose(out, model(check_input).detach().numpy(), atol=2e-5, rtol=1e-5)


def prepare(folder: Path, seed: int):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    x, y = load_digits(return_X_y=True)
    x = (x / 16).astype("float32")
    y = y.astype("int64")
    train, hold = train_test_split(np.arange(len(y)), test_size=0.4, stratify=y, random_state=seed)
    val, test = train_test_split(hold, test_size=0.5, stratify=y[hold], random_state=seed)
    data = dict(x_val=x[val], y_val=y[val], x_test=x[test], y_test=y[test], x_cal=x[train[:128]])
    xx, yy = torch.from_numpy(x[train]), torch.from_numpy(y[train])
    teacher = fit(network(256, 128), xx, yy, 48, 0.003, seed)
    export(teacher, folder / "baseline.onnx", xx[:32])
    for fraction, name in [(0.50, "prune50"), (0.25, "prune75")]:
        smaller = fit(prune(teacher, xx, fraction), xx, yy, 16, 0.001, seed)
        export(smaller, folder / (name + ".onnx"), xx[:32])
    for name, guide in [("small", None), ("distilled", teacher)]:
        torch.manual_seed(seed + 1)
        model = fit(network(48, 24), xx, yy, 65, 0.005, seed + 1, guide)
        export(model, folder / (name + ".onnx"), xx[:32])
    return data, dict(
        dataset="UCI handwritten digits",
        train=len(train),
        features="8 × 8 grayscale, row-major, divide by 16",
        torch=str(torch.__version__),
    )
