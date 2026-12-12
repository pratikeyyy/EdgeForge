"""Collect a local, shareable GPU result archive. Never sends files anywhere."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from adaptive import load_vision, select
from paired_report import report as paired_report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("gpu-results"))
    p.add_argument("--count", type=int, default=300)
    a = p.parse_args()
    if not torch.cuda.is_available():
        p.error(
            "No CUDA runtime detected. Use a GPU runtime or install a matching CUDA build of PyTorch."
        )
    if a.out.exists() or a.out.with_suffix(".zip").exists():
        p.error("Use a fresh output path.")
    for name in ["mobile", "resnet", "vit"]:
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("vision.py")),
                "--device",
                "cuda",
                "--model",
                name,
                "--count",
                str(a.count),
                "--out",
                str(a.out),
            ],
            check=True,
        )
    rows, v, _, ref = load_vision(a.out)
    report = {
        goal: select(rows, v, ref, goal=goal)
        for goal in ("bytes", "p95_ms", "energy_mj", "vram_mib")
    }
    (a.out / "choices.json").write_text(json.dumps(report, indent=2))
    summary = paired_report(a.out)
    (a.out / "comparison.md").write_text(summary, encoding="utf-8")
    with ZipFile(a.out.with_suffix(".zip"), "x", compression=ZIP_DEFLATED) as z:
        z.writestr("comparison.md", summary)
        for name in ("mobile", "resnet", "vit", "choices"):
            f = a.out / (name + ".json")
            z.write(f, arcname=f.name)
    print({g: d["winner"] for g, d in report.items()})
    print(a.out.with_suffix(".zip"))


if __name__ == "__main__":
    main()
