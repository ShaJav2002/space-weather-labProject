import json
import os
from time import perf_counter

os.environ["KERAS_BACKEND"] = "torch"
os.environ.setdefault("OMP_NUM_THREADS", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from keras import Input, Sequential, layers
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.models import load_model
from keras.optimizers import Adam
from keras.utils import set_random_seed

from src.baselines.models import baseline_layers
from src.data_pipeline import CONFIG, ROOT, SAVED, prepare_data
from src.metrics import evaluate


def main():
    # Task 1: Literature and task definition are in research/literature.md.
    # Task 2: Build chronological splits and save training-only scaling.
    with np.load(prepare_data()) as data:
        x_train, y_train = data["x_train"], data["y_train"]
        x_val, y_val = data["x_val"], data["y_val"]
        x_test, y_test = data["x_test"], data["y_test"]
        last = data["last_dst"]
        times = data["test_time"] + np.timedelta64(CONFIG["lead_hours"], "h")

    models = SAVED / "baselines"
    results = ROOT / CONFIG["experiments_dir"]
    models.mkdir(parents=True, exist_ok=True)
    results.mkdir(exist_ok=True)
    manifest = {}
    scores = []
    history_plot, loss_axis = plt.subplots(figsize=(8, 4))
    predictions = pd.DataFrame({"target_time": times, "actual": y_test, "Persistence": last})

    # Task 3: Same data and settings for four baselines. Keep the best validation epoch.
    for name in ("MLP", "CNN", "GRU", "LSTM"):
        set_random_seed(CONFIG["seed"])
        model = Sequential([Input(x_train.shape[1:]), *baseline_layers(name), layers.Dense(1)])
        model.compile(optimizer=Adam(CONFIG["learning_rate"]), loss="mse")
        path = models / (name + "_best.keras")
        history = model.fit(
            x_train, y_train, validation_data=(x_val, y_val),
            epochs=CONFIG["epochs"], batch_size=CONFIG["batch_size"], verbose=2,
            callbacks=[ModelCheckpoint(path, save_best_only=True),
                       EarlyStopping(patience=CONFIG["patience"])],
        )
        log = pd.DataFrame(history.history)
        log.index += 1
        log.to_csv(results / (name + "_history.csv"), index_label="epoch")
        loss_axis.plot(log.index, log.val_loss, label=name)

        # Task 4: Reload the saved model, then score the untouched test set.
        model = load_model(path, compile=False)
        predicted = model.predict(x_test, verbose=0).ravel()
        predictions[name] = predicted
        example = x_test[:1]
        model(example, training=False).detach().cpu().numpy()
        start = perf_counter()
        for _ in range(30):
            model(example, training=False).detach().cpu().numpy()
        latency = (perf_counter() - start) * 1000 / 30
        scores.append(dict(model=name, **evaluate(y_test, predicted, last),
                           params_m=model.count_params() / 1e6, latency_ms=latency))
        manifest[name] = dict(file=path.relative_to(SAVED).as_posix(), framework="Keras / PyTorch",
                              parameters=model.count_params(), size_mb=path.stat().st_size / 1e6,
                              best_validation_epoch=int(log.val_loss.idxmin()),
                              best_validation_loss=float(log.val_loss.min()), epochs_run=len(log))

    scores.append(dict(model="Persistence", **evaluate(y_test, last, last)))
    table = pd.DataFrame(scores).sort_values("mae_nt")
    table.to_csv(results / "lab3_baselines_table.csv", index=False)
    predictions.to_csv(results / "test_predictions.csv", index=False)
    (SAVED / "weights_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    loss_axis.set(xlabel="Epoch", ylabel="Validation MSE")
    loss_axis.legend()
    history_plot.tight_layout()
    history_plot.savefig(results / "learning_curves.png")
    best = table.loc[table.model != "Persistence", "model"].iloc[0]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(times[:96], y_test[:96], label="Actual")
    ax.plot(times[:96], predictions[best][:96], label=best)
    ax.set(ylabel="Dst (nT)", xlabel="UTC target time")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(results / "forecast_plot.png")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

