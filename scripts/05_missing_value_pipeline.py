from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# Project configuration
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
TRAIN_INPUT_PATH = RAW_DATA_DIR / "train.csv"
TEST_INPUT_PATH = RAW_DATA_DIR / "test.csv"

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "missing"
REPORTS_DIR = OUTPUT_ROOT / "reports"
PLOTS_DIR = OUTPUT_ROOT / "plots"
PROCESSED_DIR = OUTPUT_ROOT / "processed"
LOGS_DIR = PROJECT_ROOT / "logs"

TRAIN_OUTPUT_PATH = PROCESSED_DIR / "train_missing_fixed.csv"
TEST_OUTPUT_PATH = PROCESSED_DIR / "test_missing_fixed.csv"

MISSING_BEFORE_REPORT_PATH = REPORTS_DIR / "01_missing_summary.csv"
STRATEGY_REPORT_PATH = REPORTS_DIR / "02_missing_strategy.csv"
MISSING_AFTER_REPORT_PATH = REPORTS_DIR / "03_missing_after_treatment.csv"
JSON_REPORT_PATH = REPORTS_DIR / "04_missing_report.json"
ROUNDTRIP_REPORT_PATH = REPORTS_DIR / "05_roundtrip_validation.csv"

MISSING_BEFORE_PLOT_PATH = PLOTS_DIR / "missing_before.png"
MISSING_AFTER_PLOT_PATH = PLOTS_DIR / "missing_after.png"

LOG_PATH = LOGS_DIR / "05_missing_value_pipeline_v3.log"

TARGET_COLUMN = "SalePrice"
ID_COLUMN = "Id"
GROUP_COLUMN = "Neighborhood"

CSV_READ_OPTIONS = {
    "low_memory": False,
}

CSV_WRITE_OPTIONS = {
    "index": False,
    "encoding": "utf-8",
}


# =============================================================================
# Safe categorical sentinel values
# =============================================================================
# IMPORTANT:
# Do not use strings such as "None", "NA", "N/A", "null" or "NaN".
# pandas.read_csv interprets many of them as missing values on reload.
# These safe tokens survive CSV round trips.

SAFE_SENTINELS = {
    "garage": "NoGarage",
    "basement": "NoBasement",
    "fireplace": "NoFireplace",
    "pool": "NoPool",
    "fence": "NoFence",
    "alley": "NoAlley",
    "misc": "NoMiscFeature",
    "masonry": "NoMasonry",
    "generic": "UnknownCategory",
}


# =============================================================================
# House Prices domain rules
# =============================================================================

SEMANTIC_CATEGORICAL_RULES: dict[str, str] = {
    # Alley access
    "Alley": SAFE_SENTINELS["alley"],

    # Basement absence
    "BsmtQual": SAFE_SENTINELS["basement"],
    "BsmtCond": SAFE_SENTINELS["basement"],
    "BsmtExposure": SAFE_SENTINELS["basement"],
    "BsmtFinType1": SAFE_SENTINELS["basement"],
    "BsmtFinType2": SAFE_SENTINELS["basement"],

    # Fireplace absence
    "FireplaceQu": SAFE_SENTINELS["fireplace"],

    # Garage absence
    "GarageType": SAFE_SENTINELS["garage"],
    "GarageFinish": SAFE_SENTINELS["garage"],
    "GarageQual": SAFE_SENTINELS["garage"],
    "GarageCond": SAFE_SENTINELS["garage"],

    # Pool absence
    "PoolQC": SAFE_SENTINELS["pool"],

    # Fence absence
    "Fence": SAFE_SENTINELS["fence"],

    # Miscellaneous feature absence
    "MiscFeature": SAFE_SENTINELS["misc"],

    # Masonry veneer absence
    "MasVnrType": SAFE_SENTINELS["masonry"],
}

SEMANTIC_NUMERIC_ZERO_COLUMNS = {
    # Basement-related numeric features
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "BsmtFullBath",
    "BsmtHalfBath",

    # Garage-related numeric features
    "GarageYrBlt",
    "GarageCars",
    "GarageArea",

    # Masonry-related numeric feature
    "MasVnrArea",

    # Other absent amenity values
    "PoolArea",
    "MiscVal",
}

TRAIN_MODE_COLUMNS = {
    "MSZoning",
    "Utilities",
    "Exterior1st",
    "Exterior2nd",
    "Electrical",
    "KitchenQual",
    "Functional",
    "SaleType",
}

GROUP_MEDIAN_COLUMNS = {
    "LotFrontage",
}


# =============================================================================
# Data classes
# =============================================================================

@dataclass
class ImputationAction:
    dataset: str
    column: str
    original_dtype: str
    missing_before: int
    missing_percent_before: float
    strategy: str
    fill_value: Any
    missing_after: int


@dataclass
class ValidationResult:
    check: str
    passed: bool
    details: str


# =============================================================================
# Logging and directories
# =============================================================================

def prepare_directories() -> None:
    for directory in (
        REPORTS_DIR,
        PLOTS_DIR,
        PROCESSED_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("missing_value_pipeline_v3")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


# =============================================================================
# File and schema validation
# =============================================================================

def validate_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    if not path.is_file():
        raise ValueError(f"Expected a file but found: {path}")


def load_raw_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    validate_file(TRAIN_INPUT_PATH)
    validate_file(TEST_INPUT_PATH)

    train_df = pd.read_csv(TRAIN_INPUT_PATH, **CSV_READ_OPTIONS)
    test_df = pd.read_csv(TEST_INPUT_PATH, **CSV_READ_OPTIONS)

    validate_raw_schema(train_df, test_df)

    return train_df, test_df


def validate_raw_schema(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    if train_df.empty:
        raise ValueError("Training dataset is empty.")

    if test_df.empty:
        raise ValueError("Test dataset is empty.")

    if TARGET_COLUMN not in train_df.columns:
        raise ValueError(
            f"Training data must contain '{TARGET_COLUMN}'."
        )

    if TARGET_COLUMN in test_df.columns:
        raise ValueError(
            f"Test data must not contain '{TARGET_COLUMN}'."
        )

    train_feature_columns = [
        column
        for column in train_df.columns
        if column != TARGET_COLUMN
    ]

    if train_feature_columns != list(test_df.columns):
        missing_in_test = sorted(
            set(train_feature_columns) - set(test_df.columns)
        )
        extra_in_test = sorted(
            set(test_df.columns) - set(train_feature_columns)
        )

        raise ValueError(
            "Train/test feature schema or order mismatch.\n"
            f"Missing in test: {missing_in_test}\n"
            f"Extra in test: {extra_in_test}"
        )

    if train_df.columns.duplicated().any():
        duplicates = train_df.columns[
            train_df.columns.duplicated()
        ].tolist()
        raise ValueError(
            f"Duplicate train columns detected: {duplicates}"
        )

    if test_df.columns.duplicated().any():
        duplicates = test_df.columns[
            test_df.columns.duplicated()
        ].tolist()
        raise ValueError(
            f"Duplicate test columns detected: {duplicates}"
        )

    if train_df[TARGET_COLUMN].isna().any():
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' contains missing values."
        )

    if ID_COLUMN in train_df.columns:
        if train_df[ID_COLUMN].isna().any():
            raise ValueError("Train IDs contain missing values.")
        if train_df[ID_COLUMN].duplicated().any():
            raise ValueError("Duplicate train IDs detected.")

    if ID_COLUMN in test_df.columns:
        if test_df[ID_COLUMN].isna().any():
            raise ValueError("Test IDs contain missing values.")
        if test_df[ID_COLUMN].duplicated().any():
            raise ValueError("Duplicate test IDs detected.")


# =============================================================================
# Report helpers
# =============================================================================

def create_missing_summary(
    df: pd.DataFrame,
    dataset_name: str,
) -> pd.DataFrame:
    summary = pd.DataFrame(
        {
            "Dataset": dataset_name,
            "Column": df.columns,
            "DataType": df.dtypes.astype(str).to_numpy(),
            "MissingCount": df.isna().sum().to_numpy(),
            "MissingPercent": (
                df.isna().mean().mul(100).round(4).to_numpy()
            ),
            "NonNullCount": df.notna().sum().to_numpy(),
            "UniqueValues": df.nunique(dropna=True).to_numpy(),
        }
    )

    return (
        summary.loc[summary["MissingCount"] > 0]
        .sort_values(
            ["MissingPercent", "Column"],
            ascending=[False, True],
        )
        .reset_index(drop=True)
    )


def create_complete_after_report(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    for dataset_name, df in (
        ("Train", train_df),
        ("Test", test_df),
    ):
        frame = pd.DataFrame(
            {
                "Dataset": dataset_name,
                "Column": df.columns,
                "DataType": df.dtypes.astype(str).to_numpy(),
                "MissingAfter": df.isna().sum().to_numpy(),
                "UniqueValues": df.nunique(dropna=True).to_numpy(),
            }
        )
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def sanitize_json(value: Any) -> Any:
    """
    Recursively convert NumPy/pandas objects into JSON-safe native
    Python values.

    This handles nested dictionaries and lists as well as NumPy scalar
    types such as np.bool_, np.int64 and np.float64.
    """
    if value is None:
        return None

    if isinstance(value, dict):
        return {
            str(key): sanitize_json(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [sanitize_json(item) for item in value]

    if isinstance(value, np.ndarray):
        return [sanitize_json(item) for item in value.tolist()]

    if isinstance(value, (np.bool_, bool)):
        return bool(value)

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)

    if isinstance(value, float):
        return None if np.isnan(value) else value

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if value is pd.NA:
        return None

    return value


# =============================================================================
# Plotting
# =============================================================================

def save_missing_plot(
    summary: pd.DataFrame,
    path: Path,
    title: str,
    top_n: int = 25,
) -> None:
    if summary.empty or summary["MissingCount"].sum() == 0:
        plt.figure(figsize=(10, 5))
        plt.text(
            0.5,
            0.5,
            "No missing values",
            ha="center",
            va="center",
            fontsize=16,
        )
        plt.axis("off")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return

    plot_df = (
        summary.groupby("Column", as_index=False)
        .agg({"MissingPercent": "max"})
        .nlargest(top_n, "MissingPercent")
        .sort_values("MissingPercent")
    )

    plt.figure(figsize=(11, 8))
    plt.barh(
        plot_df["Column"],
        plot_df["MissingPercent"],
    )
    plt.xlabel("Missing values (%)")
    plt.ylabel("Column")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


# =============================================================================
# Statistics helpers
# =============================================================================

def safe_mode(
    series: pd.Series,
    fallback: str = SAFE_SENTINELS["generic"],
) -> Any:
    values = series.mode(dropna=True)

    if values.empty:
        return fallback

    candidate = values.iloc[0]

    if isinstance(candidate, str):
        normalized = candidate.strip().lower()

        # Do not reintroduce CSV-parsed NA sentinel strings.
        unsafe_tokens = {
            "",
            "none",
            "na",
            "n/a",
            "nan",
            "null",
        }

        if normalized in unsafe_tokens:
            return fallback

    return candidate


def safe_median(series: pd.Series) -> float:
    numeric = pd.to_numeric(series, errors="coerce")
    median_value = numeric.median()

    if pd.isna(median_value):
        return 0.0

    return float(median_value)


def count_missing(df: pd.DataFrame, column: str) -> int:
    if column not in df.columns:
        return 0

    return int(df[column].isna().sum())


# =============================================================================
# Imputation operations
# =============================================================================

def apply_constant_fill(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    column: str,
    fill_value: Any,
    strategy: str,
    actions: list[ImputationAction],
) -> None:
    for dataset_name, df in (
        ("Train", train_df),
        ("Test", test_df),
    ):
        if column not in df.columns:
            continue

        missing_before = int(df[column].isna().sum())

        if missing_before == 0:
            continue

        original_dtype = str(df[column].dtype)
        missing_percent_before = round(
            float(df[column].isna().mean() * 100),
            4,
        )

        df[column] = df[column].fillna(fill_value)

        actions.append(
            ImputationAction(
                dataset=dataset_name,
                column=column,
                original_dtype=original_dtype,
                missing_before=missing_before,
                missing_percent_before=missing_percent_before,
                strategy=strategy,
                fill_value=fill_value,
                missing_after=int(df[column].isna().sum()),
            )
        )


def apply_group_median_fill(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    column: str,
    group_column: str,
    actions: list[ImputationAction],
) -> None:
    if column not in train_df.columns:
        return

    global_median = safe_median(train_df[column])

    if group_column not in train_df.columns:
        apply_constant_fill(
            train_df,
            test_df,
            column,
            global_median,
            "GlobalMedianFallback",
            actions,
        )
        return

    group_medians = (
        train_df.groupby(group_column, dropna=False)[column]
        .median()
    )

    for dataset_name, df in (
        ("Train", train_df),
        ("Test", test_df),
    ):
        if column not in df.columns:
            continue

        missing_before = int(df[column].isna().sum())

        if missing_before == 0:
            continue

        original_dtype = str(df[column].dtype)
        missing_percent_before = round(
            float(df[column].isna().mean() * 100),
            4,
        )

        mapped_medians = df[group_column].map(group_medians)

        df[column] = (
            df[column]
            .fillna(mapped_medians)
            .fillna(global_median)
        )

        actions.append(
            ImputationAction(
                dataset=dataset_name,
                column=column,
                original_dtype=original_dtype,
                missing_before=missing_before,
                missing_percent_before=missing_percent_before,
                strategy="TrainGroupMedianThenGlobalMedian",
                fill_value=(
                    f"{group_column} median; "
                    f"global fallback={global_median}"
                ),
                missing_after=int(df[column].isna().sum()),
            )
        )


# =============================================================================
# Imputation stages
# =============================================================================

def apply_semantic_categorical_rules(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    actions: list[ImputationAction],
) -> None:
    for column, fill_value in sorted(
        SEMANTIC_CATEGORICAL_RULES.items()
    ):
        apply_constant_fill(
            train_df,
            test_df,
            column,
            fill_value,
            f"SemanticAbsence:{fill_value}",
            actions,
        )


def apply_semantic_numeric_rules(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    actions: list[ImputationAction],
) -> None:
    for column in sorted(SEMANTIC_NUMERIC_ZERO_COLUMNS):
        apply_constant_fill(
            train_df,
            test_df,
            column,
            0,
            "SemanticAbsence:NumericZero",
            actions,
        )


def apply_group_median_rules(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    actions: list[ImputationAction],
) -> None:
    for column in sorted(GROUP_MEDIAN_COLUMNS):
        apply_group_median_fill(
            train_df,
            test_df,
            column,
            GROUP_COLUMN,
            actions,
        )


def apply_train_mode_rules(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    actions: list[ImputationAction],
) -> None:
    for column in sorted(TRAIN_MODE_COLUMNS):
        if column not in train_df.columns:
            continue

        train_missing = count_missing(train_df, column)
        test_missing = count_missing(test_df, column)

        if train_missing == 0 and test_missing == 0:
            continue

        fill_value = safe_mode(train_df[column])

        apply_constant_fill(
            train_df,
            test_df,
            column,
            fill_value,
            "TrainMode",
            actions,
        )


def apply_remaining_numeric_fallbacks(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    actions: list[ImputationAction],
) -> None:
    feature_columns = [
        column
        for column in train_df.columns
        if column != TARGET_COLUMN
    ]

    numeric_columns = train_df[
        feature_columns
    ].select_dtypes(include=np.number).columns

    for column in numeric_columns:
        train_missing = count_missing(train_df, column)
        test_missing = count_missing(test_df, column)

        if train_missing == 0 and test_missing == 0:
            continue

        fill_value = safe_median(train_df[column])

        apply_constant_fill(
            train_df,
            test_df,
            column,
            fill_value,
            "TrainMedianFallback",
            actions,
        )


def apply_remaining_categorical_fallbacks(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    actions: list[ImputationAction],
) -> None:
    feature_columns = [
        column
        for column in train_df.columns
        if column != TARGET_COLUMN
    ]

    categorical_columns = train_df[
        feature_columns
    ].select_dtypes(exclude=np.number).columns

    for column in categorical_columns:
        train_missing = count_missing(train_df, column)
        test_missing = count_missing(test_df, column)

        if train_missing == 0 and test_missing == 0:
            continue

        fill_value = safe_mode(
            train_df[column],
            fallback=SAFE_SENTINELS["generic"],
        )

        apply_constant_fill(
            train_df,
            test_df,
            column,
            fill_value,
            "TrainModeFallback",
            actions,
        )


def run_imputation_pipeline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> list[ImputationAction]:
    actions: list[ImputationAction] = []

    apply_semantic_categorical_rules(
        train_df,
        test_df,
        actions,
    )

    apply_semantic_numeric_rules(
        train_df,
        test_df,
        actions,
    )

    apply_group_median_rules(
        train_df,
        test_df,
        actions,
    )

    apply_train_mode_rules(
        train_df,
        test_df,
        actions,
    )

    apply_remaining_numeric_fallbacks(
        train_df,
        test_df,
        actions,
    )

    apply_remaining_categorical_fallbacks(
        train_df,
        test_df,
        actions,
    )

    return actions


# =============================================================================
# In-memory validation
# =============================================================================

def validate_processed_in_memory(
    original_train: pd.DataFrame,
    original_test: pd.DataFrame,
    processed_train: pd.DataFrame,
    processed_test: pd.DataFrame,
) -> list[ValidationResult]:
    results: list[ValidationResult] = []

    checks = [
        ValidationResult(
            check="train_row_count_preserved",
            passed=(
                len(original_train) == len(processed_train)
            ),
            details=(
                f"before={len(original_train)}, "
                f"after={len(processed_train)}"
            ),
        ),
        ValidationResult(
            check="test_row_count_preserved",
            passed=(
                len(original_test) == len(processed_test)
            ),
            details=(
                f"before={len(original_test)}, "
                f"after={len(processed_test)}"
            ),
        ),
        ValidationResult(
            check="train_column_order_preserved",
            passed=(
                list(original_train.columns)
                == list(processed_train.columns)
            ),
            details=(
                f"before={original_train.shape[1]}, "
                f"after={processed_train.shape[1]}"
            ),
        ),
        ValidationResult(
            check="test_column_order_preserved",
            passed=(
                list(original_test.columns)
                == list(processed_test.columns)
            ),
            details=(
                f"before={original_test.shape[1]}, "
                f"after={processed_test.shape[1]}"
            ),
        ),
        ValidationResult(
            check="train_features_have_zero_missing",
            passed=(
                processed_train.drop(
                    columns=[TARGET_COLUMN],
                    errors="ignore",
                )
                .isna()
                .sum()
                .sum()
                == 0
            ),
            details=(
                "remaining="
                f"{int(processed_train.drop(columns=[TARGET_COLUMN], errors='ignore').isna().sum().sum())}"
            ),
        ),
        ValidationResult(
            check="test_has_zero_missing",
            passed=(
                processed_test.isna().sum().sum() == 0
            ),
            details=(
                f"remaining={int(processed_test.isna().sum().sum())}"
            ),
        ),
    ]

    results.extend(checks)

    failed = [result for result in results if not result.passed]

    if failed:
        details = "\n".join(
            f"{item.check}: {item.details}"
            for item in failed
        )
        raise ValueError(
            "In-memory validation failed:\n"
            f"{details}"
        )

    return results


# =============================================================================
# Disk round-trip validation
# =============================================================================

def write_processed_datasets(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    train_df.to_csv(
        TRAIN_OUTPUT_PATH,
        **CSV_WRITE_OPTIONS,
    )

    test_df.to_csv(
        TEST_OUTPUT_PATH,
        **CSV_WRITE_OPTIONS,
    )


def reload_processed_datasets(
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Use normal pandas defaults intentionally.
    # This reproduces exactly how Step 6 reads these CSVs.
    reloaded_train = pd.read_csv(
        TRAIN_OUTPUT_PATH,
        low_memory=False,
    )
    reloaded_test = pd.read_csv(
        TEST_OUTPUT_PATH,
        low_memory=False,
    )

    return reloaded_train, reloaded_test


def validate_disk_roundtrip(
    expected_train: pd.DataFrame,
    expected_test: pd.DataFrame,
    reloaded_train: pd.DataFrame,
    reloaded_test: pd.DataFrame,
) -> list[ValidationResult]:
    results = [
        ValidationResult(
            check="roundtrip_train_shape",
            passed=(
                expected_train.shape == reloaded_train.shape
            ),
            details=(
                f"expected={expected_train.shape}, "
                f"actual={reloaded_train.shape}"
            ),
        ),
        ValidationResult(
            check="roundtrip_test_shape",
            passed=(
                expected_test.shape == reloaded_test.shape
            ),
            details=(
                f"expected={expected_test.shape}, "
                f"actual={reloaded_test.shape}"
            ),
        ),
        ValidationResult(
            check="roundtrip_train_columns",
            passed=(
                list(expected_train.columns)
                == list(reloaded_train.columns)
            ),
            details=(
                f"expected={len(expected_train.columns)}, "
                f"actual={len(reloaded_train.columns)}"
            ),
        ),
        ValidationResult(
            check="roundtrip_test_columns",
            passed=(
                list(expected_test.columns)
                == list(reloaded_test.columns)
            ),
            details=(
                f"expected={len(expected_test.columns)}, "
                f"actual={len(reloaded_test.columns)}"
            ),
        ),
        ValidationResult(
            check="roundtrip_train_zero_missing",
            passed=(
                reloaded_train.drop(
                    columns=[TARGET_COLUMN],
                    errors="ignore",
                )
                .isna()
                .sum()
                .sum()
                == 0
            ),
            details=(
                "remaining="
                f"{int(reloaded_train.drop(columns=[TARGET_COLUMN], errors='ignore').isna().sum().sum())}"
            ),
        ),
        ValidationResult(
            check="roundtrip_test_zero_missing",
            passed=(
                reloaded_test.isna().sum().sum() == 0
            ),
            details=(
                f"remaining={int(reloaded_test.isna().sum().sum())}"
            ),
        ),
    ]

    failed = [result for result in results if not result.passed]

    if failed:
        train_remaining = (
            reloaded_train.drop(
                columns=[TARGET_COLUMN],
                errors="ignore",
            )
            .isna()
            .sum()
        )
        train_remaining = train_remaining[
            train_remaining > 0
        ].to_dict()

        test_remaining = reloaded_test.isna().sum()
        test_remaining = test_remaining[
            test_remaining > 0
        ].to_dict()

        failed_text = "\n".join(
            f"{item.check}: {item.details}"
            for item in failed
        )

        raise ValueError(
            "CSV round-trip validation failed.\n"
            f"{failed_text}\n"
            f"Train columns still missing: {train_remaining}\n"
            f"Test columns still missing: {test_remaining}"
        )

    return results


# =============================================================================
# Report saving
# =============================================================================

def save_reports(
    original_train: pd.DataFrame,
    original_test: pd.DataFrame,
    processed_train: pd.DataFrame,
    processed_test: pd.DataFrame,
    before_summary: pd.DataFrame,
    actions: list[ImputationAction],
    validation_results: list[ValidationResult],
) -> None:
    before_summary.to_csv(
        MISSING_BEFORE_REPORT_PATH,
        index=False,
    )

    strategy_df = pd.DataFrame(
        [
            {
                "Dataset": action.dataset,
                "Column": action.column,
                "OriginalDataType": action.original_dtype,
                "MissingBefore": action.missing_before,
                "MissingPercentBefore": (
                    action.missing_percent_before
                ),
                "Strategy": action.strategy,
                "FillValue": action.fill_value,
                "MissingAfter": action.missing_after,
            }
            for action in actions
        ]
    )

    if not strategy_df.empty:
        strategy_df = strategy_df.sort_values(
            ["Dataset", "Column"]
        ).reset_index(drop=True)

    strategy_df.to_csv(
        STRATEGY_REPORT_PATH,
        index=False,
    )

    after_report = create_complete_after_report(
        processed_train,
        processed_test,
    )
    after_report.to_csv(
        MISSING_AFTER_REPORT_PATH,
        index=False,
    )

    validation_df = pd.DataFrame(
        [asdict(result) for result in validation_results]
    )
    validation_df.to_csv(
        ROUNDTRIP_REPORT_PATH,
        index=False,
    )

    json_report = {
        "version": "3.0",
        "root_cause_fixed": (
            "Unsafe sentinel string 'None' could be parsed back "
            "as NaN by pandas.read_csv."
        ),
        "safe_sentinels": SAFE_SENTINELS,
        "train": {
            "rows": int(processed_train.shape[0]),
            "columns": int(processed_train.shape[1]),
            "missing_before": int(
                original_train.isna().sum().sum()
            ),
            "missing_after_in_memory": int(
                processed_train.isna().sum().sum()
            ),
        },
        "test": {
            "rows": int(processed_test.shape[0]),
            "columns": int(processed_test.shape[1]),
            "missing_before": int(
                original_test.isna().sum().sum()
            ),
            "missing_after_in_memory": int(
                processed_test.isna().sum().sum()
            ),
        },
        "actions": [
            sanitize_json(asdict(action))
            for action in actions
        ],
        "validation": [
            sanitize_json(asdict(result))
            for result in validation_results
        ],
        "outputs": {
            "train": str(TRAIN_OUTPUT_PATH),
            "test": str(TEST_OUTPUT_PATH),
        },
    }

    with JSON_REPORT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            sanitize_json(json_report),
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    start_time = time.perf_counter()

    prepare_directories()
    logger = setup_logging()

    logger.info("=" * 80)
    logger.info("HOUSE PRICES - MISSING VALUE PIPELINE VERSION 3")
    logger.info("=" * 80)

    train_df, test_df = load_raw_datasets()

    original_train = train_df.copy(deep=True)
    original_test = test_df.copy(deep=True)

    train_missing_before = int(
        train_df.isna().sum().sum()
    )
    test_missing_before = int(
        test_df.isna().sum().sum()
    )

    logger.info("Train shape: %s", train_df.shape)
    logger.info("Test shape: %s", test_df.shape)
    logger.info(
        "Train missing cells before: %s",
        train_missing_before,
    )
    logger.info(
        "Test missing cells before: %s",
        test_missing_before,
    )

    train_before_summary = create_missing_summary(
        train_df,
        "Train",
    )
    test_before_summary = create_missing_summary(
        test_df,
        "Test",
    )

    before_summary = pd.concat(
        [train_before_summary, test_before_summary],
        ignore_index=True,
    )

    save_missing_plot(
        before_summary,
        MISSING_BEFORE_PLOT_PATH,
        "Missing Values Before Treatment",
    )

    actions = run_imputation_pipeline(
        train_df,
        test_df,
    )

    in_memory_results = validate_processed_in_memory(
        original_train,
        original_test,
        train_df,
        test_df,
    )

    write_processed_datasets(
        train_df,
        test_df,
    )

    reloaded_train, reloaded_test = (
        reload_processed_datasets()
    )

    roundtrip_results = validate_disk_roundtrip(
        train_df,
        test_df,
        reloaded_train,
        reloaded_test,
    )

    all_validation_results = (
        in_memory_results + roundtrip_results
    )

    # The round-trip reloaded versions are the true final artifacts.
    after_summary_for_plot = pd.concat(
        [
            create_missing_summary(
                reloaded_train,
                "Train",
            ),
            create_missing_summary(
                reloaded_test,
                "Test",
            ),
        ],
        ignore_index=True,
    )

    save_missing_plot(
        after_summary_for_plot,
        MISSING_AFTER_PLOT_PATH,
        "Missing Values After Treatment and CSV Reload",
    )

    save_reports(
        original_train,
        original_test,
        reloaded_train,
        reloaded_test,
        before_summary,
        actions,
        all_validation_results,
    )

    logger.info(
        "Imputation actions applied: %s",
        len(actions),
    )
    logger.info(
        "Train missing after in-memory treatment: %s",
        int(train_df.isna().sum().sum()),
    )
    logger.info(
        "Test missing after in-memory treatment: %s",
        int(test_df.isna().sum().sum()),
    )
    logger.info(
        "Train missing after CSV reload: %s",
        int(
            reloaded_train.drop(
                columns=[TARGET_COLUMN],
                errors="ignore",
            )
            .isna()
            .sum()
            .sum()
        ),
    )
    logger.info(
        "Test missing after CSV reload: %s",
        int(reloaded_test.isna().sum().sum()),
    )
    logger.info(
        "Processed train saved to: %s",
        TRAIN_OUTPUT_PATH,
    )
    logger.info(
        "Processed test saved to: %s",
        TEST_OUTPUT_PATH,
    )
    logger.info(
        "Round-trip validation: PASSED"
    )
    logger.info(
        "Execution time: %.2f seconds",
        time.perf_counter() - start_time,
    )
    logger.info("=" * 80)


if __name__ == "__main__":
    main()