"""Lab 4 Task 4: standalone inference with exact grouped Shapley values."""
import argparse
import json
import os
from itertools import product
from math import comb
from pathlib import Path
from time import perf_counter

os.environ["KERAS_BACKEND"] = "torch"
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import pandas as pd
from keras.models import load_model

SAVED = Path(__file__).resolve().parents[1] / "saved_models"
MISSING_MARKERS = [9999, 999.9, 999.9, 99999]


class ModelPredictor:
    def __init__(self):
        folder = SAVED / "proposed"
        self.model = load_model(folder / "best_model.keras", compile=False)
        self.calibration = json.loads((folder / "calibration.json").read_text())
        with np.load(SAVED / "preprocessors" / "scaler.npz") as scaler:
            self.mean, self.std = scaler["mean"], scaler["std"]
            self.features = scaler["features"].tolist()
        self.shape = self.model.input_shape[1:]

    def predict(self, raw_input):
        raw = np.asarray(raw_input, dtype=float)
        if raw.shape != self.shape or not np.isfinite(raw).all():
            raise ValueError(f"Expected {self.shape[0]} rows with {self.shape[1]} finite values each.")
        if (raw == MISSING_MARKERS).any():
            raise ValueError("Input contains NASA OMNI2 missing-value markers.")
        window = ((raw - self.mean) / self.std).astype("float32")
        if not np.isfinite(window).all():
            raise ValueError("Input values are too large to scale.")

        started = perf_counter()
        prediction = float(self.model(window[None], training=False).detach().cpu().numpy()[0, 0])
        latency = (perf_counter() - started) * 1000
        if not np.isfinite(prediction):
            raise ValueError("Input values are outside the model's numeric range.")
        radius = self.calibration["error_radius_nt"]
        return {
            "prediction": prediction,
            "confidence": {"nominal_coverage": self.calibration["coverage_target"],
                           "lower_nt": prediction - radius, "upper_nt": prediction + radius},
            "latency_ms": latency,
            "explanation": self.explain(window),
        }

    def explain(self, window):
        # Each coalition keeps or masks an entire feature history.
        # Zero in scaled space represents the training mean.
        masks = np.array(list(product([0, 1], repeat=len(self.features))))
        batch = (masks[:, None, :] * window).astype("float32")
        values = self.model(batch, training=False).detach().cpu().numpy().ravel()
        if not np.isfinite(values).all():
            raise ValueError("Input values are outside the explanation's numeric range.")
        count = len(self.features)
        contributions = {}
        for feature, name in enumerate(self.features):
            bit = 2 ** (count - feature - 1)
            contribution = 0.0
            for index, mask in enumerate(masks):
                if mask[feature] == 0:
                    weight = 1 / (count * comb(count - 1, int(mask.sum())))
                    contribution += weight * (float(values[index + bit]) - float(values[index]))
            contributions[name] = contribution
        return {"method": "Exact grouped Shapley, training-mean reference",
                "baseline_nt": float(values[0]), "contributions_nt": contributions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", help="CSV ordered oldest to newest, with speed,density,bz,dst")
    args = parser.parse_args()
    predictor = ModelPredictor()
    readings = pd.read_csv(args.csv)[predictor.features].to_numpy()
    print(json.dumps(predictor.predict(readings), indent=2))
