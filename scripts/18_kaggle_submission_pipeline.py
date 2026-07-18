"""
Step 18 - Kaggle Submission Pipeline

Reads:
- outputs/prediction_pipeline/predictions/test_predictions.csv

Writes:
- outputs/kaggle_submission/submission.csv
- outputs/kaggle_submission/reports/submission_summary.json

Performs:
- schema validation
- duplicate ID check
- missing value check
- prediction validation
- Kaggle-ready submission generation
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT = PROJECT_ROOT / "outputs" / "prediction_pipeline" / "predictions" / "test_predictions.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "kaggle_submission"
REPORT_DIR = OUTPUT_DIR / "reports"

SUBMISSION = OUTPUT_DIR / "submission.csv"
SUMMARY = REPORT_DIR / "submission_summary.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

required = ["Id", "SalePrice"]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

if df["Id"].duplicated().any():
    raise ValueError("Duplicate Id values found.")

if df["SalePrice"].isna().any():
    raise ValueError("SalePrice contains NaN.")

if (df["SalePrice"] < 0).any():
    raise ValueError("Negative predictions detected.")

submission = df[required].copy()
submission.to_csv(SUBMISSION, index=False)

summary = {
    "step": 18,
    "pipeline": "Kaggle Submission",
    "rows": int(len(submission)),
    "columns": required,
    "minimum_prediction": float(submission["SalePrice"].min()),
    "maximum_prediction": float(submission["SalePrice"].max()),
    "mean_prediction": float(submission["SalePrice"].mean()),
    "submission_file": str(SUBMISSION),
    "ready_for_kaggle_upload": True,
}

with open(SUMMARY, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("Submission created:", SUBMISSION)