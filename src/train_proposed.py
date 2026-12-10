"""Lab 4 Tasks 1 and 3: train and compare on the locked Lab 3 split."""
import json
import os
from time import perf_counter

os.environ["KERAS_BACKEND"] = "torch"
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import pandas as pd
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.models import load_model
from keras.optimizers import Adam
from keras.utils import set_random_seed

from src.data_pipeline import CONFIG, PREPROCESSORS, ROOT, SAVED
from src.metrics import evaluate
from src.proposed_model import build_model

RESULTS = ROOT / CONFIG["experiments_dir"] / "lab4"
PROPOSED = SAVED / "proposed" / "best_model.keras"


def train_variant(data, path, temporal=True, recent=True, weighted=True):
    set_random_seed(CONFIG["seed"])
    x_train, y_train = data["x_train"], data["y_train"]
    x_val, y_val = data["x_val"], data["y_val"]
    weights = np.where(y_train <= -50, 1.5, 1.0) if weighted else None
    model = build_model(x_train.shape[1:], temporal, recent)
    model.compile(optimizer=Adam(CONFIG["learning_rate"]), loss="mse")
    path.parent.mkdir(parents=True, exist_ok=True)
    history = model.fit(
        x_train, y_train, validation_data=(x_val, y_val), sample_weight=weights,
        epochs=CONFIG["epochs"], batch_size=CONFIG["batch_size"], verbose=2,
        callbacks=[ModelCheckpoint(path, save_best_only=True),
                   EarlyStopping(patience=CONFIG["patience"])],
    )
    best = load_model(path, compile=False)
    val_loss = history.history["val_loss"]
    metadata = {
        "file": path.relative_to(SAVED).as_posix(),
        "framework": "Keras / PyTorch",
        "parameters": best.count_params(),
        "size_mb": path.stat().st_size / 1e6,
        "best_validation_epoch": int(np.argmin(val_loss)) + 1,
        "best_validation_loss": float(min(val_loss)),
        "epochs_run": len(val_loss),
    }
    return best, metadata


def score(model, data):
    batch = data["x_test"]
    predictions = model.predict(batch, verbose=0).ravel()
    example = batch[:1]
    model(example, training=False).detach().cpu().numpy()
    started = perf_counter()
    for _ in range(30):
        model(example, training=False).detach().cpu().numpy()
    latency = (perf_counter() - started) * 1000 / 30
    metrics = evaluate(data["y_test"], predictions, data["last_dst"])
    return predictions, dict(**metrics, params_m=model.count_params() / 1e6,
                             latency_ms=latency)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    with np.load(PREPROCESSORS / "dst_windows.npz") as stored:
        data = dict(stored)
    proposed, metadata = train_variant(data, PROPOSED)
    val_errors = abs(data["y_val"] - proposed.predict(data["x_val"], verbose=0).ravel())
    (PROPOSED.parent / "calibration.json").write_text(json.dumps({
        "coverage_target": 0.9,
        "error_radius_nt": float(np.quantile(val_errors, 0.9, method="higher")),
    }, indent=2))

    manifest_path = SAVED / "weights_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["Proposed"] = metadata
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    actual = data["y_test"]
    times = data["test_time"] + np.timedelta64(CONFIG["lead_hours"], "h")
    predictions = pd.DataFrame({"target_time": times, "actual": actual, "Persistence": data["last_dst"]})
    rows = []
    for name in ("MLP", "CNN", "GRU", "LSTM", "Proposed"):
        model = proposed if name == "Proposed" else load_model(SAVED / "baselines" / f"{name}_best.keras", compile=False)
        predictions[name], metrics = score(model, data)
        rows.append(dict(model=name, **metrics))
    comparison = pd.DataFrame(rows)
    comparison.to_csv(RESULTS / "lab4_master_comparison.csv", index=False)
    predictions.to_csv(RESULTS / "predictions.csv", index=False)
    errors = predictions[["target_time", "actual", "Proposed", "Persistence"]].copy()
    errors["absolute_error"] = abs(errors.actual - errors.Proposed)
    errors.nlargest(5, "absolute_error").to_csv(RESULTS / "failure_cases.csv", index=False)
    raw = data["x_test"][0]
    with np.load(PREPROCESSORS / "scaler.npz") as scaler:
        raw = raw * scaler["std"] + scaler["mean"]
        pd.DataFrame(raw, columns=scaler["features"]).to_csv(RESULTS / "sample.csv", index=False)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
