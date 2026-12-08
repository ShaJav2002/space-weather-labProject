from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs/config.yaml").read_text())
SAVED = ROOT / CONFIG["models_dir"]
PREPROCESSORS = SAVED / "preprocessors"
FEATURES = ["speed", "density", "bz", "dst"]


def make_windows(block):
    hours = CONFIG["lookback_hours"]
    lead = CONFIG["lead_hours"]
    rows = np.arange(hours, len(block) - lead)
    values = block[FEATURES].to_numpy()
    past = values[rows[:, None] + np.arange(-hours, 0)]
    answer = values[rows + lead, 3]
    valid = np.isfinite(past).all(axis=(1, 2)) & np.isfinite(answer)
    return past[valid], answer[valid], block.index.to_numpy()[rows[valid]]


def prepare_data():
    data = pd.read_csv(ROOT / CONFIG["raw_data"], sep=r"\s+", header=None,
                       usecols=[0, 1, 2, 16, 23, 24, 40])
    data.columns = ["year", "day", "hour", "bz", "density", "speed", "dst"]
    data["time"] = pd.to_datetime(data.year * 1000 + data.day, format="%Y%j")
    data["time"] += pd.to_timedelta(data.hour, unit="h")
    data = data.set_index("time").sort_index().asfreq("h")
    data = data.replace({"bz": {999.9: np.nan}, "density": {999.9: np.nan},
                         "speed": {9999: np.nan}, "dst": {99999: np.nan}})

    cut1 = int(len(data) * CONFIG["train_fraction"])
    cut2 = int(len(data) * (CONFIG["train_fraction"] + CONFIG["validation_fraction"]))
    x_train, y_train, train_time = make_windows(data.iloc[:cut1])
    x_val, y_val, val_time = make_windows(data.iloc[cut1:cut2])
    x_test, y_test, test_time = make_windows(data.iloc[cut2:])

    mean = x_train.mean(axis=(0, 1))
    std = x_train.std(axis=(0, 1))
    std[std == 0] = 1
    PREPROCESSORS.mkdir(parents=True, exist_ok=True)
    np.savez(PREPROCESSORS / "scaler.npz", mean=mean, std=std, features=FEATURES)
    np.savez(PREPROCESSORS / "split_indices.npz",
             train=data.index.get_indexer(train_time),
             validation=data.index.get_indexer(val_time),
             test=data.index.get_indexer(test_time))

    output = PREPROCESSORS / "dst_windows.npz"
    np.savez_compressed(output, x_train=((x_train - mean) / std).astype("float32"),
                        x_val=((x_val - mean) / std).astype("float32"),
                        x_test=((x_test - mean) / std).astype("float32"),
                        y_train=y_train, y_val=y_val, y_test=y_test,
                        last_dst=x_test[:, -1, 3], test_time=test_time)
    print("Train, validation, test:", len(y_train), len(y_val), len(y_test))
    return output


if __name__ == "__main__":
    prepare_data()

