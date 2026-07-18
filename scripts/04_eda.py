from __future__ import annotations

import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "train.csv"

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "eda"
PLOTS_DIR = OUTPUT_ROOT / "plots"
REPORTS_DIR = OUTPUT_ROOT / "reports"

TARGET_COLUMN = "SalePrice"
ID_COLUMN = "Id"
TOP_CORRELATION_FEATURES = 15
TOP_MISSING_COLUMNS = 20
TOP_CATEGORICAL_FEATURES = 8


def validate_inputs() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training dataset not found: {DATA_PATH}")


def prepare_output_directories() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_data() -> pd.DataFrame:
    validate_inputs()
    df = pd.read_csv(DATA_PATH)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Required target column '{TARGET_COLUMN}' is missing.")

    return df


def save_figure(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def create_target_summary(df: pd.DataFrame) -> pd.DataFrame:
    target = df[TARGET_COLUMN].dropna()

    q1 = target.quantile(0.25)
    q3 = target.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    summary = {
        "count": int(target.count()),
        "mean": float(target.mean()),
        "median": float(target.median()),
        "std": float(target.std()),
        "minimum": float(target.min()),
        "q1": float(q1),
        "q3": float(q3),
        "maximum": float(target.max()),
        "skewness": float(target.skew()),
        "kurtosis": float(target.kurt()),
        "iqr_lower_bound": float(lower_bound),
        "iqr_upper_bound": float(upper_bound),
        "iqr_outlier_count": int(
            ((target < lower_bound) | (target > upper_bound)).sum()
        ),
    }

    return pd.DataFrame([summary])


def plot_target_distribution(df: pd.DataFrame) -> None:
    target = df[TARGET_COLUMN].dropna()

    plt.figure(figsize=(10, 6))
    plt.hist(target, bins=40, edgecolor="black")
    plt.axvline(target.mean(), linestyle="--", linewidth=2, label="Mean")
    plt.axvline(target.median(), linestyle=":", linewidth=2, label="Median")
    plt.title("SalePrice Distribution")
    plt.xlabel("SalePrice")
    plt.ylabel("Frequency")
    plt.legend()
    save_figure(PLOTS_DIR / "01_target_distribution.png")


def plot_log_target_distribution(df: pd.DataFrame) -> None:
    log_target = np.log1p(df[TARGET_COLUMN].dropna())

    plt.figure(figsize=(10, 6))
    plt.hist(log_target, bins=40, edgecolor="black")
    plt.axvline(log_target.mean(), linestyle="--", linewidth=2, label="Mean")
    plt.axvline(log_target.median(), linestyle=":", linewidth=2, label="Median")
    plt.title("Log-Transformed SalePrice Distribution")
    plt.xlabel("log1p(SalePrice)")
    plt.ylabel("Frequency")
    plt.legend()
    save_figure(PLOTS_DIR / "02_log_target_distribution.png")


def create_missing_report(df: pd.DataFrame) -> pd.DataFrame:
    report = pd.DataFrame(
        {
            "Column": df.columns,
            "MissingCount": df.isna().sum().to_numpy(),
            "MissingPercent": (df.isna().mean() * 100).round(2).to_numpy(),
            "DataType": df.dtypes.astype(str).to_numpy(),
        }
    )

    return (
        report.loc[report["MissingCount"] > 0]
        .sort_values(["MissingPercent", "Column"], ascending=[False, True])
        .reset_index(drop=True)
    )


def plot_missing_values(missing_report: pd.DataFrame) -> None:
    top_missing = missing_report.head(TOP_MISSING_COLUMNS).sort_values(
        "MissingPercent", ascending=True
    )

    if top_missing.empty:
        return

    plt.figure(figsize=(10, 8))
    plt.barh(top_missing["Column"], top_missing["MissingPercent"])
    plt.title(f"Top {len(top_missing)} Columns by Missing Percentage")
    plt.xlabel("Missing Values (%)")
    plt.ylabel("Column")
    save_figure(PLOTS_DIR / "03_missing_values.png")


def create_correlation_report(df: pd.DataFrame) -> pd.DataFrame:
    numeric_df = df.select_dtypes(include="number")
    correlation_matrix = numeric_df.corr(numeric_only=True)

    target_correlations = (
        correlation_matrix[TARGET_COLUMN]
        .drop(labels=[TARGET_COLUMN], errors="ignore")
        .sort_values(ascending=False)
        .rename("CorrelationWithSalePrice")
        .reset_index()
        .rename(columns={"index": "Feature"})
    )

    target_correlations["AbsoluteCorrelation"] = (
        target_correlations["CorrelationWithSalePrice"].abs()
    )

    return target_correlations


def plot_top_correlations(correlation_report: pd.DataFrame) -> None:
    top_features = (
        correlation_report.nlargest(
            TOP_CORRELATION_FEATURES, "AbsoluteCorrelation"
        )
        .sort_values("CorrelationWithSalePrice")
    )

    plt.figure(figsize=(10, 8))
    plt.barh(
        top_features["Feature"],
        top_features["CorrelationWithSalePrice"],
    )
    plt.title("Top Numerical Correlations with SalePrice")
    plt.xlabel("Pearson Correlation")
    plt.ylabel("Feature")
    save_figure(PLOTS_DIR / "04_top_correlations.png")


def plot_numeric_relationships(
    df: pd.DataFrame,
    correlation_report: pd.DataFrame,
) -> None:
    selected_features = (
        correlation_report.nlargest(6, "AbsoluteCorrelation")["Feature"].tolist()
    )

    for position, feature in enumerate(selected_features, start=1):
        clean = df[[feature, TARGET_COLUMN]].dropna()

        plt.figure(figsize=(8, 6))
        plt.scatter(clean[feature], clean[TARGET_COLUMN], alpha=0.55)
        plt.title(f"{feature} vs {TARGET_COLUMN}")
        plt.xlabel(feature)
        plt.ylabel(TARGET_COLUMN)
        save_figure(
            PLOTS_DIR / f"05_{position:02d}_{feature}_vs_target.png"
        )


def create_outlier_report(df: pd.DataFrame) -> pd.DataFrame:
    numeric_df = df.select_dtypes(include="number")
    rows: list[dict[str, float | int | str]] = []

    for column in numeric_df.columns:
        series = numeric_df[column].dropna()

        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outlier_count = int(
            ((series < lower_bound) | (series > upper_bound)).sum()
        )

        rows.append(
            {
                "Column": column,
                "Q1": round(float(q1), 4),
                "Q3": round(float(q3), 4),
                "IQR": round(float(iqr), 4),
                "LowerBound": round(float(lower_bound), 4),
                "UpperBound": round(float(upper_bound), 4),
                "OutlierCount": outlier_count,
                "OutlierPercent": round(
                    float(outlier_count / len(series) * 100), 2
                ),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("OutlierPercent", ascending=False)
        .reset_index(drop=True)
    )


def create_categorical_target_report(df: pd.DataFrame) -> pd.DataFrame:
    categorical_columns = df.select_dtypes(exclude="number").columns
    rows: list[dict[str, object]] = []

    for column in categorical_columns:
        grouped = (
            df.groupby(column, dropna=False)[TARGET_COLUMN]
            .agg(["count", "mean", "median"])
            .reset_index()
        )

        grouped["Feature"] = column
        grouped = grouped.rename(
            columns={
                column: "Category",
                "count": "Count",
                "mean": "MeanSalePrice",
                "median": "MedianSalePrice",
            }
        )

        grouped["Category"] = grouped["Category"].astype(str)
        rows.extend(grouped.to_dict(orient="records"))

    return pd.DataFrame(rows)


def choose_categorical_features(df: pd.DataFrame) -> list[str]:
    candidates: list[tuple[str, float]] = []

    for column in df.select_dtypes(exclude="number").columns:
        unique_count = df[column].nunique(dropna=True)

        if 2 <= unique_count <= 15:
            group_means = df.groupby(column)[TARGET_COLUMN].mean()
            if len(group_means) > 1:
                spread = float(group_means.max() - group_means.min())
                candidates.append((column, spread))

    candidates.sort(key=lambda item: item[1], reverse=True)
    return [column for column, _ in candidates[:TOP_CATEGORICAL_FEATURES]]


def plot_categorical_relationships(df: pd.DataFrame) -> None:
    selected_features = choose_categorical_features(df)

    for position, feature in enumerate(selected_features, start=1):
        grouped = (
            df.groupby(feature, dropna=False)[TARGET_COLUMN]
            .median()
            .sort_values()
        )

        labels = [str(value) for value in grouped.index]

        plt.figure(figsize=(10, 6))
        plt.bar(labels, grouped.values)
        plt.title(f"Median SalePrice by {feature}")
        plt.xlabel(feature)
        plt.ylabel("Median SalePrice")
        plt.xticks(rotation=45, ha="right")
        save_figure(
            PLOTS_DIR / f"06_{position:02d}_{feature}_median_target.png"
        )


def create_dataset_overview(df: pd.DataFrame) -> dict[str, object]:
    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    categorical_columns = df.select_dtypes(exclude="number").columns.tolist()

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numeric_columns": len(numeric_columns),
        "categorical_columns": len(categorical_columns),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_ids": (
            int(df[ID_COLUMN].duplicated().sum())
            if ID_COLUMN in df.columns
            else None
        ),
        "target": TARGET_COLUMN,
        "target_skewness": float(df[TARGET_COLUMN].skew()),
        "target_log1p_skewness": float(np.log1p(df[TARGET_COLUMN]).skew()),
    }


def main() -> None:
    start_time = time.perf_counter()

    print("=" * 72)
    print("HOUSE PRICES - PRODUCTION EDA")
    print("=" * 72)

    prepare_output_directories()
    df = load_data()

    print(f"\nDataset shape         : {df.shape}")
    print(f"Numerical columns     : {len(df.select_dtypes(include='number').columns)}")
    print(f"Categorical columns   : {len(df.select_dtypes(exclude='number').columns)}")
    print(f"Total missing cells   : {int(df.isna().sum().sum())}")
    print(f"Duplicate rows        : {int(df.duplicated().sum())}")

    target_summary = create_target_summary(df)
    target_summary.to_csv(
        REPORTS_DIR / "01_target_summary.csv",
        index=False,
    )

    missing_report = create_missing_report(df)
    missing_report.to_csv(
        REPORTS_DIR / "02_missing_report.csv",
        index=False,
    )

    correlation_report = create_correlation_report(df)
    correlation_report.to_csv(
        REPORTS_DIR / "03_target_correlations.csv",
        index=False,
    )

    outlier_report = create_outlier_report(df)
    outlier_report.to_csv(
        REPORTS_DIR / "04_outlier_report.csv",
        index=False,
    )

    categorical_target_report = create_categorical_target_report(df)
    categorical_target_report.to_csv(
        REPORTS_DIR / "05_categorical_target_summary.csv",
        index=False,
    )

    with (REPORTS_DIR / "06_dataset_overview.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            create_dataset_overview(df),
            file,
            indent=4,
            ensure_ascii=False,
        )

    plot_target_distribution(df)
    plot_log_target_distribution(df)
    plot_missing_values(missing_report)
    plot_top_correlations(correlation_report)
    plot_numeric_relationships(df, correlation_report)
    plot_categorical_relationships(df)

    generated_reports = sorted(REPORTS_DIR.glob("*"))
    generated_plots = sorted(PLOTS_DIR.glob("*"))

    print(f"\nReports generated     : {len(generated_reports)}")
    print(f"Plots generated       : {len(generated_plots)}")
    print(f"Output folder         : {OUTPUT_ROOT}")
    print(f"Execution time        : {time.perf_counter() - start_time:.2f} sec")
    print("=" * 72)


if __name__ == "__main__":
    main()