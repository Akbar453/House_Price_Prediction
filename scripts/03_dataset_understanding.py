from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "reports"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"


def validate_input_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required dataset file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a file but found something else: {path}")


def load_dataset(path: Path) -> pd.DataFrame:
    validate_input_file(path)
    return pd.read_csv(path)


def memory_usage_mb(df: pd.DataFrame) -> float:
    return float(df.memory_usage(index=True, deep=True).sum() / (1024**2))


def create_column_summary(df: pd.DataFrame) -> pd.DataFrame:
    # index=False is essential here because we need exactly one memory value
    # for each DataFrame column. Including the index creates one extra value.
    column_memory_kb = (
        df.memory_usage(index=False, deep=True)
        .reindex(df.columns)
        .div(1024)
        .round(2)
    )

    return pd.DataFrame(
        {
            "Column": df.columns,
            "DataType": df.dtypes.astype(str).to_numpy(),
            "NonNull": df.notna().sum().to_numpy(),
            "Missing": df.isna().sum().to_numpy(),
            "MissingPercent": (df.isna().mean() * 100).round(2).to_numpy(),
            "UniqueValues": df.nunique(dropna=True).to_numpy(),
            "MemoryKB": column_memory_kb.to_numpy(),
        }
    )


def create_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    numeric_df = df.select_dtypes(include="number")

    if numeric_df.empty:
        return pd.DataFrame()

    summary = numeric_df.describe().T
    summary["median"] = numeric_df.median()
    summary["variance"] = numeric_df.var()
    summary["skewness"] = numeric_df.skew()
    summary["kurtosis"] = numeric_df.kurt()
    summary.index.name = "Column"

    return summary.round(3)


def create_categorical_summary(df: pd.DataFrame) -> pd.DataFrame:
    categorical_df = df.select_dtypes(exclude="number")
    rows: list[dict[str, object]] = []

    for column in categorical_df.columns:
        series = categorical_df[column]
        value_counts = series.value_counts(dropna=True)
        mode = series.mode(dropna=True)

        rows.append(
            {
                "Column": column,
                "UniqueValues": int(series.nunique(dropna=True)),
                "TopCategory": mode.iloc[0] if not mode.empty else None,
                "TopFrequency": (
                    int(value_counts.iloc[0]) if not value_counts.empty else 0
                ),
                "Missing": int(series.isna().sum()),
                "MissingPercent": round(float(series.isna().mean() * 100), 2),
            }
        )

    return pd.DataFrame(rows)


def create_unique_report(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Column": df.columns,
            "UniqueValues": df.nunique(dropna=True).to_numpy(),
        }
    )


def build_schema(df: pd.DataFrame) -> dict[str, dict[str, object]]:
    return {
        column: {
            "dtype": str(df[column].dtype),
            "non_null": int(df[column].notna().sum()),
            "missing": int(df[column].isna().sum()),
            "missing_percent": round(float(df[column].isna().mean() * 100), 2),
            "unique": int(df[column].nunique(dropna=True)),
        }
        for column in df.columns
    }


def save_reports(train_df: pd.DataFrame, test_df: pd.DataFrame) -> list[Path]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    generated_files: list[Path] = []

    shape_report = pd.DataFrame(
        {
            "Dataset": ["Train", "Test"],
            "Rows": [train_df.shape[0], test_df.shape[0]],
            "Columns": [train_df.shape[1], test_df.shape[1]],
            "MemoryMB": [
                round(memory_usage_mb(train_df), 3),
                round(memory_usage_mb(test_df), 3),
            ],
        }
    )
    shape_path = OUTPUT_DIR / "01_shape_report.csv"
    shape_report.to_csv(shape_path, index=False)
    generated_files.append(shape_path)

    column_summary = create_column_summary(train_df)
    column_path = OUTPUT_DIR / "02_column_summary.csv"
    column_summary.to_csv(column_path, index=False)
    generated_files.append(column_path)

    missing_report = (
        column_summary.loc[
            column_summary["Missing"] > 0,
            ["Column", "DataType", "Missing", "MissingPercent"],
        ]
        .sort_values(["MissingPercent", "Column"], ascending=[False, True])
        .reset_index(drop=True)
    )
    missing_path = OUTPUT_DIR / "03_missing_report.csv"
    missing_report.to_csv(missing_path, index=False)
    generated_files.append(missing_path)

    numeric_summary = create_numeric_summary(train_df)
    numeric_path = OUTPUT_DIR / "04_numeric_summary.csv"
    numeric_summary.to_csv(numeric_path)
    generated_files.append(numeric_path)

    categorical_summary = create_categorical_summary(train_df)
    categorical_path = OUTPUT_DIR / "05_categorical_summary.csv"
    categorical_summary.to_csv(categorical_path, index=False)
    generated_files.append(categorical_path)

    unique_report = create_unique_report(train_df)
    unique_path = OUTPUT_DIR / "06_unique_values.csv"
    unique_report.to_csv(unique_path, index=False)
    generated_files.append(unique_path)

    schema_path = OUTPUT_DIR / "07_schema.json"
    with schema_path.open("w", encoding="utf-8") as file:
        json.dump(build_schema(train_df), file, indent=4, ensure_ascii=False)
    generated_files.append(schema_path)

    return generated_files


def main() -> None:
    start_time = time.perf_counter()

    print("=" * 70)
    print("HOUSE PRICE DATASET UNDERSTANDING")
    print("=" * 70)

    train_df = load_dataset(TRAIN_PATH)
    test_df = load_dataset(TEST_PATH)

    numeric_columns = train_df.select_dtypes(include="number").columns
    categorical_columns = train_df.select_dtypes(exclude="number").columns

    print(f"\nTrain Shape : {train_df.shape}")
    print(f"Test Shape  : {test_df.shape}")
    print(f"\nTrain Memory : {memory_usage_mb(train_df):.2f} MB")
    print(f"Test Memory  : {memory_usage_mb(test_df):.2f} MB")
    print(f"\nNumeric Columns     : {len(numeric_columns)}")
    print(f"Categorical Columns : {len(categorical_columns)}")

    generated_files = save_reports(train_df, test_df)

    print("\nReports Generated")
    for file_path in generated_files:
        print(f"✔ {file_path.relative_to(PROJECT_ROOT)}")

    elapsed = time.perf_counter() - start_time
    print(f"\nExecution Time : {elapsed:.2f} sec")
    print("=" * 70)


if __name__ == "__main__":
    main()