"""Read-only loopback API over completed experiment folders."""

import json
import re
import threading
import webbrowser
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse

from .policy import select


def create_app(root):
    app = FastAPI(title="EdgeForge", version="0.1.0")
    root = Path(root).resolve()

    def get(name):
        path = (root / name).resolve()
        if (
            not re.fullmatch(r"[a-zA-Z0-9_-]+", name)
            or path.parent != root
            or not (path / "report.json").is_file()
        ):
            raise HTTPException(404, "Unknown run")
        return path

    @app.get("/api/runs")
    def runs():
        return sorted(
            [
                p.name
                for p in root.glob("*")
                if (p / "index.html").exists()
                and (p / "report.json").exists()
                and re.fullmatch(r"[a-zA-Z0-9_-]+", p.name)
            ],
            key=lambda name: get(name).stat().st_mtime,
            reverse=True,
        )

    @app.get("/")
    def home():
        names = runs()
        if names:
            return RedirectResponse("/lab/" + names[0] + "/")
        return HTMLResponse(
            "<h2>No experiments yet</h2><p>Run python -m edgeforge demo --out runs/first</p>"
        )

    @app.get("/lab/{name}/")
    def lab(name: str):
        return FileResponse(get(name) / "index.html")

    @app.get("/lab/{name}/models/{file}")
    def download(name: str, file: str):
        folder = get(name) / "models"
        if (
            not re.fullmatch(r"[a-zA-Z0-9_-]+\.onnx", file)
            or not (folder / file).is_file()
            or (folder / file).resolve().parent != folder
        ):
            raise HTTPException(404)
        return FileResponse(folder / file, filename=file)

    @app.get("/api/runs/{name}")
    def report(name: str):
        return json.loads((get(name) / "report.json").read_text())

    @app.get("/api/runs/{name}/select")
    def choose(
        name: str,
        objective: Literal["size", "accuracy", "speed"] = "size",
        drop: float = 1.0,
        max_kib: float | None = None,
        max_us: float | None = None,
    ):
        rows = report(name)["rows"]
        try:
            winner = select(rows, objective, drop, max_kib, max_us)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return {
            "winner": winner,
            "download": f"/lab/{name}/models/{winner}.onnx" if winner else None,
        }

    return app


def serve(root, port):
    import uvicorn

    threading.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{port}/")).start()
    uvicorn.run(create_app(root), host="127.0.0.1", port=port)
