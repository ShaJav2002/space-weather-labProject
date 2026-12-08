import os
import numpy as np

os.environ["KERAS_BACKEND"] = "torch"
os.environ.setdefault("OMP_NUM_THREADS", "2")

from keras.models import load_model
from src.data_pipeline import PREPROCESSORS, SAVED

with np.load(PREPROCESSORS / "dst_windows.npz") as data:
    sample = data["x_test"][:1]
    actual = data["y_test"][0]
model = load_model(SAVED / "baselines/MLP_best.keras", compile=False)
print("Predicted Dst (nT):", round(float(model.predict(sample, verbose=0)[0, 0]), 2))
print("Measured Dst (nT):", actual)

