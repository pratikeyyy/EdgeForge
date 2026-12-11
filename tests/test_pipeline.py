import json

import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto, numpy_helper
from onnx import helper as h

from edgeforge.engine import run, sha, validate
from edgeforge.server import create_app


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    root = tmp_path_factory.mktemp("reports")
    # A tiny, independent linear classifier with deterministic labels.
    rng = np.random.default_rng(21)
    x = rng.normal(size=(120, 16)).astype("float32")
    w = rng.normal(size=(16, 3)).astype("float32")
    y = (x @ w).argmax(1)
    graph = h.make_graph(
        [h.make_node("MatMul", ["x", "w"], ["y"])],
        "linear",
        [h.make_tensor_value_info("x", TensorProto.FLOAT, [None, 16])],
        [h.make_tensor_value_info("y", TensorProto.FLOAT, [None, 3])],
        [numpy_helper.from_array(w, "w")],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    onnx.save(model, root / "m.onnx")
    np.savez(
        root / "d.npz", x_val=x[40:80], x_test=x[80:], y_val=y[40:80], y_test=y[80:], x_cal=x[:40]
    )
    report = run(root / "case", root / "m.onnx", root / "d.npz", iterations=50, max_kib=0)
    return root, report


def test_new_graph(experiment):
    root, r = experiment
    folder = root / "case"
    assert not r["errors"]
    assert len(r["rows"]) == 3
    assert r["rows"][0]["test"] == 100
    assert r["winner"] is None and not (folder / "selected.onnx").exists()
    for m in r["rows"]:
        assert m["sha256"] == sha(folder / "models" / (m["id"] + ".onnx"))
        assert len(json.loads((folder / (m["id"] + ".json")).read_text())["timings_us"]) == 50
    assert "__EDGEFORGE_DATA__" not in (folder / "index.html").read_text(encoding="utf8")
    with pytest.raises(FileExistsError):
        run(folder)


def test_server(experiment):
    root, _ = experiment
    c = TestClient(create_app(root))
    assert c.get("/").status_code == 200
    assert c.get("/api/runs").json() == ["case"]
    assert c.get("/api/runs/missing").status_code == 404
    assert c.get("/api/runs/case/select?drop=-1").status_code == 422
    answer = c.get("/api/runs/case/select").json()
    assert (
        c.get(answer["download"]).content
        == (root / "case" / "models" / (answer["winner"] + ".onnx")).read_bytes()
    )
    assert c.get("/lab/case/models/report.json").status_code == 404


def test_bad_shape_or_labels():
    d = dict(x_val=np.ones((10, 5), "float32"), y_val=np.arange(10))
    with pytest.raises(ValueError):
        validate(d, [None, 3])
    d["x_val"][0, 0] = np.nan
    with pytest.raises(ValueError):
        validate(d, [None, 5])


def test_structured_pruning():
    import torch

    from edgeforge.training import network, prune

    x = torch.randn(3, 64)
    small = prune(network(256, 128), x, 0.25)
    assert small[0].out_features == 64 and small[2].out_features == 32
    assert small(x).shape == (3, 10)
