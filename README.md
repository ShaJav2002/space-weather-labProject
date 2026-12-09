# Deep Learning Pipeline to Predict Geomagnetic Storm Intensity

Open this folder in VS Code. The repository matches the Week 1 layout in the supplied assignment statement. Use Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.baselines.reload_demo
```

The final command loads a bundled baseline and predicts one held-out sample. For a new run use:

```powershell
.\.venv\Scripts\python.exe -m src.baselines.train_baselines
```

## Find each task

| Guide task | File or folder |
|---|---|
| 1. Literature and problem | research/literature.md |
| 2. Cleaning, windows and chronological split | src/data_pipeline.py, configs/config.yaml, saved_models/preprocessors |
| 3. Four models, weights and validation epochs | src/baselines, saved_models/baselines, saved_models/weights_manifest.json |
| 4. Metrics, plots and gap | src/metrics.py, experiments, Geomagnetic_Storm_DL_Report.pdf |

The NASA OMNI2 file is bundled at data/omni2_2015.dat. The train command uses all four models and the same chronological split. The limit is 20 epochs with patience 4. Early stopping can finish a model sooner. The checkpoint with the lowest validation loss is reloaded before final test scoring.

MAPE excludes exactly zero Dst targets and remains sensitive to values close to zero. Directional accuracy compares the sign of the forecast change with the sign of the observed change, both relative to the latest measured Dst. Dst at or below −50 nT is a separate error slice. MAE and RMSE are in nT. Inference time is a warmed single-sample average on this machine. The forecast plot is for the continuous Dst target.

The course guide also requires a course GitHub repository tagged v1.0-lab3, individual contributions and a live reload demonstration.
