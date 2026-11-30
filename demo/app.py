"""Neural Band demo app: upload or record audio, see which instrument the models hear.

Run from the repo root:
    pip install -r demo/requirements.txt
    python -m demo.app              # then open http://localhost:8000
"""
from __future__ import annotations

import io
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from demo import models  # noqa: E402
from src.config import CLASS_CODES, CLASSES, SAMPLE_RATE  # noqa: E402

HERE = Path(__file__).resolve().parent
MAX_SECONDS = 60

app = FastAPI(title="Neural Band demo")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
if (ROOT / "results").exists():
    app.mount("/results", StaticFiles(directory=ROOT / "results"), name="results")


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/api/models")
def list_models():
    out = []
    for m in models.MODELS.values():
        ok, note = m.available()
        out.append({"key": m.key, "name": m.name, "description": m.description,
                    "available": ok, "note": note, "score_kind": m.score_kind})
    return out


@app.get("/api/results")
def results():
    """The project's held-out test-set numbers (results/test/*.csv)."""
    test = ROOT / "results" / "test"
    try:
        summary = pd.read_csv(test / "summary.csv").astype(object)
        summary = summary.where(summary.notna(), "")
        per_class = pd.read_csv(test / "per_class_f1.csv")
    except FileNotFoundError:
        return {"summary": [], "per_class": [], "classes": []}
    figs = {p.stem.replace("confusion_", ""): f"/results/test/{p.name}" for p in test.glob("confusion_*.png")}
    return {"summary": summary.to_dict(orient="records"),
            "per_class": per_class.to_dict(orient="records"),
            "classes": [{"code": c, "name": CLASSES[c]} for c in CLASS_CODES],
            "confusion": figs}


def read_audio(raw: bytes) -> np.ndarray:
    try:
        y, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
    except Exception:
        try:  # mp3 / m4a etc. via librosa's audioread fallback (needs ffmpeg)
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".audio", delete=False) as f:
                f.write(raw)
            y, sr = librosa.load(f.name, sr=None, mono=True)
            os.unlink(f.name)
        except Exception as e:
            raise HTTPException(400, f"Could not decode audio: {e}") from e
    y = y[: int(sr * MAX_SECONDS)]
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
    if not np.any(np.abs(y) > 1e-4):
        raise HTTPException(400, "The audio is silent.")
    return y.astype(np.float32)


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), model: str = Form("ast_zs")):
    if model not in models.MODELS:
        raise HTTPException(400, f"unknown model {model}")
    y = read_audio(await file.read())
    t0 = time.time()
    try:
        res = models.run(model, y)
    except RuntimeError as e:
        raise HTTPException(400, str(e)) from e
    except OSError as e:  # e.g. Hugging Face download failed
        raise HTTPException(503, f"Could not load model weights: {e}") from e
    res["seconds"] = round(len(y) / SAMPLE_RATE, 2)
    res["elapsed_s"] = round(time.time() - t0, 2)
    res["spectrogram"] = models.spectrogram_preview(y)
    return JSONResponse(res)


def main():
    import argparse
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--preload", action="store_true", help="load AST weights at startup")
    a = ap.parse_args()
    if a.preload:
        print("Loading AST weights ...")
        models.MODELS["ast_zs"]._load()
    print(f"\n  Neural Band demo → http://localhost:{a.port}\n")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
