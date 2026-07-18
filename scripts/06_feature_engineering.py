from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


# =============================================================================
# Configuration
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = PROJECT_ROOT / "outputs" / "missing" / "processed"
TRAIN_INPUT_PATH = INPUT_DIR / "train_missing_fixed.csv"
TEST_INPUT_PATH = INPUT_DIR / "test_missing_fixed.csv"

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "features"
PROCESSED_DIR = OUTPUT_ROOT / "processed"
REPORTS_DIR = OUTPUT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"

TRAIN_OUTPUT_PATH = PROCESSED_DIR / "train_feature_engineered.csv"
TEST_OUTPUT_PATH = PROCESSED_DIR / "test_feature_engineered.csv"

FEATURE_REPORT_PATH = REPORTS_DIR / "01_engineered_features.csv"
DATASET_REPORT_PATH = REPORTS_DIR / "02_dataset_summary.csv"
JSON_REPORT_PATH = REPORTS_DIR / "03_feature_engineering_report.json"

LOG_PATH = LOGS_DIR / "06_feature_engineering.log"

TARGET_COLUMN = "SalePrice"
ID_COLUMN = "Id"

REFERENCE_YEAR_COLUMN = "YrSold"
BUILT_YEAR_COLUMN = "YearBuilt"
REMODEL_YEAR_COLUMN = "YearRemodAdd"
GARAGE_YEAR_COLUMN = "GarageYrBlt"


# =============================================================================
# Data classes
# =============================================================================

@dataclass
class FeatureRecord:
    feature: str
    description: str
    formula: str
    dtype: str
    train_min: float | int | None
    train_max: float | int | None
    train_mean: float | None
    train_missing: int
    test_missing: int


# =============================================================================
# Logging and directories
# =============================================================================

def prepare_directories() -> None:
    for directory in [PROCESSED_DIR, REPORTS_DIR, LOGS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("feature_engineering")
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
# IO and validation
# =============================================================================

def validate_input_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required input file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a file but found something else: {path}")


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    validate_input_file(TRAIN_INPUT_PATH)
    validate_input_file(TEST_INPUT_PATH)

    train_df = pd.read_csv(TRAIN_INPUT_PATH)
    test_df = pd.read_csv(TEST_INPUT_PATH)

    if TARGET_COLUMN not in train_df.columns:
        raise ValueError(
            f"Training dataset must contain target column '{TARGET_COLUMN}'."
        )

    if TARGET_COLUMN in test_df.columns:
        raise ValueError(
            f"Test dataset must not contain target column '{TARGET_COLUMN}'."
        )

    train_features = set(train_df.columns) - {TARGET_COLUMN}
    test_features = set(test_df.columns)

    if train_features != test_features:
        raise ValueError(
            "Train and test feature columns do not match before "
            "feature engineering."
        )

    if train_df.drop(columns=[TARGET_COLUMN]).isna().sum().sum() != 0:
        raise ValueError(
            "Train features still contain missing values. "
            "Run Step 5 first."
        )

    if test_df.isna().sum().sum() != 0:
        raise ValueError(
            "Test dataset still contains missing values. "
            "Run Step 5 first."
        )

    return train_df, test_df


# =============================================================================
# Utility functions
# =============================================================================

def existing_sum(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    available = [column for column in columns if column in df.columns]

    if not available:
        return pd.Series(0.0, index=df.index)

    return df[available].sum(axis=1)


def existing_binary(
    df: pd.DataFrame,
    column: str,
    positive_test: Callable[[pd.Series], pd.Series],
) -> pd.Series:
    if column not in df.columns:
        return pd.Series(0, index=df.index, dtype="int8")

    return positive_test(df[column]).astype("int8")


def safe_age(
    df: pd.DataFrame,
    reference_column: str,
    source_column: str,
) -> pd.Series:
    if (
        reference_column not in df.columns
        or source_column not in df.columns
    ):
        return pd.Series(0, index=df.index, dtype="int64")

    age = df[reference_column] - df[source_column]
    return age.clip(lower=0)


def add_feature(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_name: str,
    train_values: pd.Series,
    test_values: pd.Series,
) -> None:
    if feature_name in train_df.columns or feature_name in test_df.columns:
        raise ValueError(
            f"Engineered feature already exists: {feature_name}"
        )

    train_df[feature_name] = train_values
    test_df[feature_name] = test_values


# =============================================================================
# Feature engineering
# =============================================================================

def engineer_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> list[tuple[str, str, str]]:
    definitions: list[tuple[str, str, str]] = []

    def register(
        name: str,
        description: str,
        formula: str,
        train_values: pd.Series,
        test_values: pd.Series,
    ) -> None:
        add_feature(
            train_df,
            test_df,
            name,
            train_values,
            test_values,
        )
        definitions.append((name, description, formula))

    register(
        "HouseAge",
        "Age of the house at the time of sale.",
        "YrSold - YearBuilt",
        safe_age(train_df, REFERENCE_YEAR_COLUMN, BUILT_YEAR_COLUMN),
        safe_age(test_df, REFERENCE_YEAR_COLUMN, BUILT_YEAR_COLUMN),
    )

    register(
        "RemodelAge",
        "Years since the latest remodel at sale time.",
        "YrSold - YearRemodAdd",
        safe_age(train_df, REFERENCE_YEAR_COLUMN, REMODEL_YEAR_COLUMN),
        safe_age(test_df, REFERENCE_YEAR_COLUMN, REMODEL_YEAR_COLUMN),
    )

    register(
        "GarageAge",
        "Age of the garage at sale time.",
        "YrSold - GarageYrBlt",
        safe_age(train_df, REFERENCE_YEAR_COLUMN, GARAGE_YEAR_COLUMN),
        safe_age(test_df, REFERENCE_YEAR_COLUMN, GARAGE_YEAR_COLUMN),
    )

    register(
        "IsRemodeled",
        "Whether the property was remodeled after construction.",
        "YearRemodAdd > YearBuilt",
        existing_binary(
            train_df,
            REMODEL_YEAR_COLUMN,
            lambda _: (
                train_df[REMODEL_YEAR_COLUMN]
                > train_df[BUILT_YEAR_COLUMN]
            ),
        ),
        existing_binary(
            test_df,
            REMODEL_YEAR_COLUMN,
            lambda _: (
                test_df[REMODEL_YEAR_COLUMN]
                > test_df[BUILT_YEAR_COLUMN]
            ),
        ),
    )

    total_bath_train = (
        train_df.get("FullBath", 0)
        + 0.5 * train_df.get("HalfBath", 0)
        + train_df.get("BsmtFullBath", 0)
        + 0.5 * train_df.get("BsmtHalfBath", 0)
    )
    total_bath_test = (
        test_df.get("FullBath", 0)
        + 0.5 * test_df.get("HalfBath", 0)
        + test_df.get("BsmtFullBath", 0)
        + 0.5 * test_df.get("BsmtHalfBath", 0)
    )

    register(
        "TotalBathrooms",
        "Weighted total number of bathrooms.",
        "FullBath + 0.5*HalfBath + BsmtFullBath + 0.5*BsmtHalfBath",
        total_bath_train,
        total_bath_test,
    )

    porch_columns = [
        "OpenPorchSF",
        "EnclosedPorch",
        "3SsnPorch",
        "ScreenPorch",
        "WoodDeckSF",
    ]

    register(
        "TotalPorchSF",
        "Combined porch and deck area.",
        "OpenPorchSF + EnclosedPorch + 3SsnPorch + ScreenPorch + WoodDeckSF",
        existing_sum(train_df, porch_columns),
        existing_sum(test_df, porch_columns),
    )

    living_columns = [
        "GrLivArea",
        "TotalBsmtSF",
        "GarageArea",
        "WoodDeckSF",
        "OpenPorchSF",
    ]

    register(
        "TotalUsableArea",
        "Combined major usable indoor and attached areas.",
        "GrLivArea + TotalBsmtSF + GarageArea + WoodDeckSF + OpenPorchSF",
        existing_sum(train_df, living_columns),
        existing_sum(test_df, living_columns),
    )

    total_sf_columns = [
        "TotalBsmtSF",
        "1stFlrSF",
        "2ndFlrSF",
    ]

    register(
        "TotalHouseSF",
        "Combined basement and above-ground floor area.",
        "TotalBsmtSF + 1stFlrSF + 2ndFlrSF",
        existing_sum(train_df, total_sf_columns),
        existing_sum(test_df, total_sf_columns),
    )

    outdoor_columns = [
        "WoodDeckSF",
        "OpenPorchSF",
        "EnclosedPorch",
        "3SsnPorch",
        "ScreenPorch",
        "PoolArea",
    ]

    register(
        "TotalOutdoorSF",
        "Combined outdoor amenity area.",
        "WoodDeckSF + OpenPorchSF + EnclosedPorch + 3SsnPorch + ScreenPorch + PoolArea",
        existing_sum(train_df, outdoor_columns),
        existing_sum(test_df, outdoor_columns),
    )

    register(
        "TotalRooms",
        "Total major rooms including bedrooms and kitchens.",
        "TotRmsAbvGrd + BedroomAbvGr + KitchenAbvGr",
        existing_sum(
            train_df,
            ["TotRmsAbvGrd", "BedroomAbvGr", "KitchenAbvGr"],
        ),
        existing_sum(
            test_df,
            ["TotRmsAbvGrd", "BedroomAbvGr", "KitchenAbvGr"],
        ),
    )

    register(
        "HasGarage",
        "Whether the property has garage capacity.",
        "GarageArea > 0",
        existing_binary(
            train_df,
            "GarageArea",
            lambda series: series > 0,
        ),
        existing_binary(
            test_df,
            "GarageArea",
            lambda series: series > 0,
        ),
    )

    register(
        "HasBasement",
        "Whether the property has basement area.",
        "TotalBsmtSF > 0",
        existing_binary(
            train_df,
            "TotalBsmtSF",
            lambda series: series > 0,
        ),
        existing_binary(
            test_df,
            "TotalBsmtSF",
            lambda series: series > 0,
        ),
    )

    register(
        "HasFireplace",
        "Whether the property has at least one fireplace.",
        "Fireplaces > 0",
        existing_binary(
            train_df,
            "Fireplaces",
            lambda series: series > 0,
        ),
        existing_binary(
            test_df,
            "Fireplaces",
            lambda series: series > 0,
        ),
    )

    register(
        "HasPool",
        "Whether the property has pool area.",
        "PoolArea > 0",
        existing_binary(
            train_df,
            "PoolArea",
            lambda series: series > 0,
        ),
        existing_binary(
            test_df,
            "PoolArea",
            lambda series: series > 0,
        ),
    )

    register(
        "HasSecondFloor",
        "Whether the property has a second floor.",
        "2ndFlrSF > 0",
        existing_binary(
            train_df,
            "2ndFlrSF",
            lambda series: series > 0,
        ),
        existing_binary(
            test_df,
            "2ndFlrSF",
            lambda series: series > 0,
        ),
    )

    register(
        "HasWoodDeck",
        "Whether the property has a wood deck.",
        "WoodDeckSF > 0",
        existing_binary(
            train_df,
            "WoodDeckSF",
            lambda series: series > 0,
        ),
        existing_binary(
            test_df,
            "WoodDeckSF",
            lambda series: series > 0,
        ),
    )

    register(
        "HasOpenPorch",
        "Whether the property has an open porch.",
        "OpenPorchSF > 0",
        existing_binary(
            train_df,
            "OpenPorchSF",
            lambda series: series > 0,
        ),
        existing_binary(
            test_df,
            "OpenPorchSF",
            lambda series: series > 0,
        ),
    )

    quality_train = (
        train_df.get("OverallQual", 0)
        * train_df.get("GrLivArea", 0)
    )
    quality_test = (
        test_df.get("OverallQual", 0)
        * test_df.get("GrLivArea", 0)
    )

    register(
        "QualityLivingScore",
        "Interaction between overall quality and living area.",
        "OverallQual * GrLivArea",
        quality_train,
        quality_test,
    )

    condition_train = (
        train_df.get("OverallQual", 0)
        * train_df.get("OverallCond", 0)
    )
    condition_test = (
        test_df.get("OverallQual", 0)
        * test_df.get("OverallCond", 0)
    )

    register(
        "OverallHouseScore",
        "Interaction between overall quality and condition.",
        "OverallQual * OverallCond",
        condition_train,
        condition_test,
    )

    garage_score_train = (
        train_df.get("GarageCars", 0)
        * train_df.get("GarageArea", 0)
    )
    garage_score_test = (
        test_df.get("GarageCars", 0)
        * test_df.get("GarageArea", 0)
    )

    register(
        "GarageScore",
        "Interaction between garage capacity and area.",
        "GarageCars * GarageArea",
        garage_score_train,
        garage_score_test,
    )

    register(
        "TotalAmenityCount",
        "Count of major binary amenities.",
        "HasGarage + HasBasement + HasFireplace + HasPool + HasSecondFloor + HasWoodDeck + HasOpenPorch",
        existing_sum(
            train_df,
            [
                "HasGarage",
                "HasBasement",
                "HasFireplace",
                "HasPool",
                "HasSecondFloor",
                "HasWoodDeck",
                "HasOpenPorch",
            ],
        ),
        existing_sum(
            test_df,
            [
                "HasGarage",
                "HasBasement",
                "HasFireplace",
                "HasPool",
                "HasSecondFloor",
                "HasWoodDeck",
                "HasOpenPorch",
            ],
        ),
    )

    return definitions


# =============================================================================
# Reporting
# =============================================================================

def build_feature_records(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    definitions: list[tuple[str, str, str]],
) -> list[FeatureRecord]:
    records: list[FeatureRecord] = []

    for feature, description, formula in definitions:
        train_series = train_df[feature]

        records.append(
            FeatureRecord(
                feature=feature,
                description=description,
                formula=formula,
                dtype=str(train_series.dtype),
                train_min=(
                    float(train_series.min())
                    if pd.api.types.is_numeric_dtype(train_series)
                    else None
                ),
                train_max=(
                    float(train_series.max())
                    if pd.api.types.is_numeric_dtype(train_series)
                    else None
                ),
                train_mean=(
                    float(train_series.mean())
                    if pd.api.types.is_numeric_dtype(train_series)
                    else None
                ),
                train_missing=int(train_series.isna().sum()),
                test_missing=int(test_df[feature].isna().sum()),
            )
        )

    return records


def save_reports(
    original_train: pd.DataFrame,
    original_test: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    records: list[FeatureRecord],
) -> None:
    records_df = pd.DataFrame([asdict(record) for record in records])
    records_df.to_csv(FEATURE_REPORT_PATH, index=False)

    summary_df = pd.DataFrame(
        {
            "Dataset": ["Train", "Test"],
            "Rows": [train_df.shape[0], test_df.shape[0]],
            "ColumnsBefore": [
                original_train.shape[1],
                original_test.shape[1],
            ],
            "ColumnsAfter": [
                train_df.shape[1],
                test_df.shape[1],
            ],
            "EngineeredFeatures": [
                len(records),
                len(records),
            ],
            "MissingAfter": [
                int(train_df.isna().sum().sum()),
                int(test_df.isna().sum().sum()),
            ],
        }
    )
    summary_df.to_csv(DATASET_REPORT_PATH, index=False)

    report = {
        "input": {
            "train_path": str(TRAIN_INPUT_PATH),
            "test_path": str(TEST_INPUT_PATH),
        },
        "output": {
            "train_path": str(TRAIN_OUTPUT_PATH),
            "test_path": str(TEST_OUTPUT_PATH),
        },
        "train": {
            "rows": int(train_df.shape[0]),
            "columns_before": int(original_train.shape[1]),
            "columns_after": int(train_df.shape[1]),
            "missing_after": int(train_df.isna().sum().sum()),
        },
        "test": {
            "rows": int(test_df.shape[0]),
            "columns_before": int(original_test.shape[1]),
            "columns_after": int(test_df.shape[1]),
            "missing_after": int(test_df.isna().sum().sum()),
        },
        "engineered_features": [asdict(record) for record in records],
    }

    with JSON_REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)


# =============================================================================
# Final validation
# =============================================================================

def validate_engineered_data(
    original_train: pd.DataFrame,
    original_test: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    definitions: list[tuple[str, str, str]],
) -> None:
    if train_df.shape[0] != original_train.shape[0]:
        raise ValueError("Train row count changed during feature engineering.")

    if test_df.shape[0] != original_test.shape[0]:
        raise ValueError("Test row count changed during feature engineering.")

    feature_names = [name for name, _, _ in definitions]

    if len(feature_names) != len(set(feature_names)):
        raise ValueError("Duplicate engineered feature names detected.")

    for feature in feature_names:
        if feature not in train_df.columns:
            raise ValueError(f"Train missing engineered feature: {feature}")
        if feature not in test_df.columns:
            raise ValueError(f"Test missing engineered feature: {feature}")

    train_feature_columns = [
        column
        for column in train_df.columns
        if column != TARGET_COLUMN
    ]

    if train_feature_columns != list(test_df.columns):
        raise ValueError(
            "Train/test feature order mismatch after feature engineering."
        )

    if train_df.isna().sum().sum() != 0:
        missing = train_df.isna().sum()
        missing = missing[missing > 0]
        raise ValueError(
            f"Train contains missing values after feature engineering: "
            f"{missing.to_dict()}"
        )

    if test_df.isna().sum().sum() != 0:
        missing = test_df.isna().sum()
        missing = missing[missing > 0]
        raise ValueError(
            f"Test contains missing values after feature engineering: "
            f"{missing.to_dict()}"
        )

    numeric_df = train_df[feature_names].select_dtypes(include="number")

    if np.isinf(numeric_df.to_numpy()).any():
        raise ValueError("Infinite values detected in engineered features.")

    if ID_COLUMN in train_df.columns:
        if train_df[ID_COLUMN].duplicated().any():
            raise ValueError("Duplicate train IDs detected.")

    if ID_COLUMN in test_df.columns:
        if test_df[ID_COLUMN].duplicated().any():
            raise ValueError("Duplicate test IDs detected.")


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    start_time = time.perf_counter()

    prepare_directories()
    logger = setup_logging()

    logger.info("=" * 78)
    logger.info("HOUSE PRICES - FEATURE ENGINEERING PIPELINE")
    logger.info("=" * 78)

    train_df, test_df = load_datasets()

    original_train = train_df.copy(deep=True)
    original_test = test_df.copy(deep=True)

    logger.info("Train shape before: %s", train_df.shape)
    logger.info("Test shape before: %s", test_df.shape)

    definitions = engineer_features(train_df, test_df)

    validate_engineered_data(
        original_train,
        original_test,
        train_df,
        test_df,
        definitions,
    )

    records = build_feature_records(
        train_df,
        test_df,
        definitions,
    )

    train_df.to_csv(TRAIN_OUTPUT_PATH, index=False)
    test_df.to_csv(TEST_OUTPUT_PATH, index=False)

    save_reports(
        original_train,
        original_test,
        train_df,
        test_df,
        records,
    )

    logger.info("Engineered features created: %s", len(definitions))
    logger.info("Train shape after: %s", train_df.shape)
    logger.info("Test shape after: %s", test_df.shape)
    logger.info("Train missing values: %s", train_df.isna().sum().sum())
    logger.info("Test missing values: %s", test_df.isna().sum().sum())
    logger.info("Processed train saved to: %s", TRAIN_OUTPUT_PATH)
    logger.info("Processed test saved to: %s", TEST_OUTPUT_PATH)
    logger.info(
        "Execution time: %.2f seconds",
        time.perf_counter() - start_time,
    )
    logger.info("=" * 78)


if __name__ == "__main__":
    main()