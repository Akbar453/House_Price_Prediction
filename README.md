# House Prices XGBoost — Stepwise Project

## Run order

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts\01_validate_dataset.py
python scripts\02_inspect_dataset.py
```

## Current steps

1. `01_validate_dataset.py` — checks files, schema, target, IDs, shapes and missing cells.
2. `02_inspect_dataset.py` — loads data, prints initial overview and saves a column-level report.

Generated report:

`outputs/reports/initial_data_summary.csv`
