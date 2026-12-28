"""Catch invalid input-cast placement without requiring GPU hardware."""

import onnx
import torch

from edgeforge.engine import convert
from edgeforge.training import export, network


def test_fp16_cast_order_and_io(tmp_path):
    original = tmp_path / "model.onnx"
    target = tmp_path / "model-fp16.onnx"
    export(network(8, 4).eval(), original, torch.zeros(1, 64))
    convert(original, target, "fp16", None)
    model = onnx.load(target)
    onnx.checker.check_model(model)
    graph = model.graph
    assert graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    assert graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    assert any(t.data_type == onnx.TensorProto.FLOAT16 for t in graph.initializer)
