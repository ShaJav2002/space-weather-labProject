"""FastAPI dashboard for the historical Dst experiment."""
from functools import lru_cache
from pathlib import Path
from threading import Lock

import pandas as pd
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.inference import ModelPredictor

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
RESULTS = ROOT / "experiments" / "lab4"
app = FastAPI(title="Dst Observatory")
app.mount("/assets", StaticFiles(directory=WEB), name="assets")
prediction_lock = Lock()


@lru_cache
def get_predictor():
    return ModelPredictor()


@app.get("/")
def home():
    return FileResponse(WEB / "index.html")


@app.get("/api/benchmark")
def benchmark():
    if not (RESULTS / "lab4_ablation_table.csv").exists():
        raise HTTPException(503, "Complete the training and ablation commands first.")
    scores = pd.read_csv(RESULTS / "lab4_master_comparison.csv")
    ablations = pd.read_csv(RESULTS / "lab4_ablation_table.csv")
    predictions = pd.read_csv(RESULTS / "predictions.csv")
    failures = pd.read_csv(RESULTS / "failure_cases.csv")
    return {"models": scores.to_dict("records"), "ablations": ablations.to_dict("records"),
            "timeline": predictions.to_dict("records"), "failures": failures.to_dict("records")}


@app.get("/api/sample")
def sample():
    return FileResponse(RESULTS / "sample.csv", filename="dst_sample.csv", media_type="text/csv")


@app.post("/api/predict")
def predict(csv_text: str = Body("", media_type="text/plain")):
    from io import StringIO
    try:
        with prediction_lock:
            predictor = get_predictor()
            source = StringIO(csv_text) if csv_text.strip() else RESULTS / "sample.csv"
            readings = pd.read_csv(source)[predictor.features].to_numpy()
            return predictor.predict(readings)
    except (ValueError, KeyError) as error:
        raise HTTPException(422, str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(503, "Train the proposed model to generate its saved artifacts.") from error
