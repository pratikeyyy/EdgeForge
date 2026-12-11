"""Verify the selected demo artifact by replaying independent test predictions."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/digits")
summary = json.loads((folder / "report.json").read_text())
winner = next(r for r in summary["rows"] if r["id"] == summary["winner"])
path = folder / "selected.onnx"
assert hashlib.sha256(path.read_bytes()).hexdigest() == winner["sha256"]
x, y = load_digits(return_X_y=True)
seed = summary["meta"]["seed"]
_, hold = train_test_split(np.arange(len(y)), test_size=0.4, stratify=y, random_state=seed)
_, test = train_test_split(hold, test_size=0.5, stratify=y[hold], random_state=seed)
s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
pred = [
    int(s.run(None, {"features": (x[i : i + 1] / 16).astype("float32")})[0].argmax()) for i in test
]
print("Predictions", pred[:10])
print("Expected   ", y[test][:10].tolist())
print("Correct", np.sum(pred == y[test]), "of", len(test))
assert np.sum(pred == y[test]) == winner["test_correct"], (
    "Runtime results differ from recorded accuracy"
)
