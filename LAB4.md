# Lab 4 | Six-hour Dst forecasts

## Dashboard

From the repository root in VS Code PowerShell, reuse the existing environment:

```powershell
..\.final-env\Scripts\python.exe -m pip install -r requirements-lab4.txt
..\.final-env\Scripts\python.exe -m uvicorn src.dashboard:app --host 127.0.0.1 --port 8040
```

Open http://127.0.0.1:8040. For a fresh clone, create a Python 3.12 environment with `py -3.12 -m venv .venv` and use `.\.venv\Scripts\python.exe` in place of the existing interpreter.

Run Forecast uses the bundled held-out CSV when the file field is empty. To use your own CSV, supply 24 hourly rows from oldest to newest, with columns `speed,density,bz,dst` in OMNI2 units (km/s, cm^-3, nT, nT). The forecast is six hours after issue time. The most recent input is the completed hour before issue time.

## Assignment tasks

| Task | Implementation |
| --- | --- |
| 1. Proposed architecture | `src/proposed_model.py`, `src/train_proposed.py` |
| 2. Four controlled variants | `src/ablation_study.py`, `saved_models/ablations/`, `experiments/lab4/lab4_ablation_table.csv` |
| 3. Same split comparison and error audit | `src/metrics.py`, `experiments/lab4/lab4_master_comparison.csv`, `experiments/lab4/failure_cases.csv`, Lab 4 report |
| 4. Standalone inference | `src/inference.py`, `saved_models/proposed/best_model.keras`, `saved_models/weights_manifest.json` |

```powershell
..\.final-env\Scripts\python.exe src/inference.py experiments/lab4/sample.csv
..\.final-env\Scripts\python.exe -m src.train_proposed
..\.final-env\Scripts\python.exe -m src.ablation_study
```

Run the first line alone for the saved-weights demo. The other two commands reproduce training and the ablations using the bundled Lab 3 windows. The dashboard uses historical data and the validation-derived interval is an estimate, without guaranteed coverage under distribution shift.

The full proposed model records 8.65 nT MAE versus 8.33 nT for the strongest Lab 3 baseline. The unweighted ablation records 8.25 nT, with trade-offs in RMSE, storm MAE, and latency. The full model is kept as the proposed checkpoint for the predeclared comparison.
