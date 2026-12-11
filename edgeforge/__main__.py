import argparse
import json
from pathlib import Path

from .engine import inspect_graph, run, system_info


def main():
    p = argparse.ArgumentParser(
        prog="edgeforge",
        description="Benchmark ONNX classifier variants with deployment constraints",
    )
    commands = p.add_subparsers(dest="action", required=True)
    commands.add_parser("doctor", help="Report runtime providers and hardware")
    inspect = commands.add_parser("inspect", help="Inspect a single-file ONNX graph")
    inspect.add_argument("model", type=Path)
    serve = commands.add_parser("serve", help="Open the local dashboard and API")
    serve.add_argument("--root", type=Path, default=Path("runs"))
    serve.add_argument("--port", type=int, default=8765)
    for action in ("demo", "optimize"):
        c = commands.add_parser(action)
        if action == "optimize":
            c.add_argument("--model", required=True, type=Path)
            c.add_argument("--data", required=True, type=Path)
        c.add_argument("--out", required=True, type=Path)
        c.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
        c.add_argument("--threads", type=int, default=1)
        c.add_argument("--iterations", type=int, default=1000)
        c.add_argument("--seed", type=int, default=42)
        c.add_argument(
            "--drop", type=float, default=1.0, help="maximum validation loss in percentage points"
        )
        c.add_argument("--objective", choices=("size", "speed", "accuracy"), default="size")
        c.add_argument("--max-kib", type=float)
        c.add_argument("--max-us", type=float, help="p95 latency ceiling in microseconds")
    args = vars(p.parse_args())
    action = args.pop("action")
    if action == "doctor":
        print(json.dumps(system_info(), indent=2))
    elif action == "inspect":
        print(json.dumps(inspect_graph(args["model"]), indent=2))
    elif action == "serve":
        from .server import serve

        serve(**args)
    else:
        report = run(**args)
        print("Selected", report["winner"] or "no feasible candidate")
        print(args["out"] / "index.html")


if __name__ == "__main__":
    main()
