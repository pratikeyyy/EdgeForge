"""Build an independent, small three-class ONNX classifier and evaluation archive."""

from pathlib import Path

import numpy as np
from onnx import TensorProto, numpy_helper, save
from onnx import helper as h
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def main():
    x, y = load_wine(return_X_y=True)
    a, b, c, d = train_test_split(x, y, test_size=0.40, random_state=11, stratify=y)
    val, test, y_val, y_test = train_test_split(b, d, test_size=0.5, random_state=11, stratify=d)
    scaler = StandardScaler().fit(a)

    def normalize(u):
        return scaler.transform(u).astype("float32")

    lr = LogisticRegression().fit(normalize(a), c)
    w = numpy_helper.from_array(lr.coef_.T.astype("float32"), "w")
    bias = numpy_helper.from_array(lr.intercept_.astype("float32"), "bias")
    graph = h.make_graph(
        [
            h.make_node("MatMul", ["x", "w"], ["z"], name="dense"),
            h.make_node("Add", ["z", "bias"], ["y"], name="logits"),
        ],
        "wine",
        [h.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 13])],
        [h.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 3])],
        [w, bias],
    )
    folder = Path("wine-input")
    folder.mkdir()
    save(
        h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9),
        folder / "wine.onnx",
    )
    np.savez(
        folder / "data.npz",
        x_val=normalize(val),
        x_test=normalize(test),
        y_val=y_val,
        y_test=y_test,
        x_cal=normalize(a),
    )
    np.savez(folder / "preprocessing.npz", mean=scaler.mean_, scale=scaler.scale_)


if __name__ == "__main__":
    main()
