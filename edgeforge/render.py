"""Render a network-free report with optional embedded demo weights and error slices."""

import base64
import json
from pathlib import Path


def render(out, report, embed=False):
    out = Path(out)
    assets = {}
    examples = None
    if embed:
        import numpy as np
        from sklearn.datasets import load_digits
        from sklearn.model_selection import train_test_split

        seed = report["meta"]["seed"]
        x, y = load_digits(return_X_y=True)
        train, hold = train_test_split(
            np.arange(len(y)), test_size=0.4, stratify=y, random_state=seed
        )
        _, test = train_test_split(hold, test_size=0.5, stratify=y[hold], random_state=seed)
        preds = {}
        for r in report["rows"]:
            name = r["id"]
            assets[name] = base64.b64encode(
                (out / "models" / (name + ".onnx")).read_bytes()
            ).decode("ascii")
            preds[name] = json.loads((out / (name + ".json")).read_text())["test_pred"]
        examples = dict(x=x[test].astype(int).tolist(), y=y[test].tolist(), pred=preds)
    payload = json.dumps(
        [report, assets, examples], separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")
    template = Path(__file__).with_name("lab.html").read_text(encoding="utf8")
    (out / "index.html").write_text(
        template.replace('"__EDGEFORGE_DATA__"', payload), encoding="utf8"
    )
