from __future__ import annotations

import json
import logging
import pickle
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import OneHotEncoder


# =============================================================================
# Configuration
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = PROJECT_ROOT / "outputs" / "features" / "processed"
TRAIN_INPUT_PATH = INPUT_DIR / "train_feature_engineered.csv"
TEST_INPUT_PATH = INPUT_DIR / "test_feature_engineered.csv"

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "encoding"
PROCESSED_DIR = OUTPUT_ROOT / "processed"
REPORTS_DIR = OUTPUT_ROOT / "reports"
ARTIFACTS_DIR = OUTPUT_ROOT / "artifacts"
LOGS_DIR = PROJECT_ROOT / "logs"

TRAIN_ENCODED_CSV_PATH = PROCESSED_DIR / "train_encoded.csv"
TEST_ENCODED_CSV_PATH = PROCESSED_DIR / "test_encoded.csv"

TRAIN_SPARSE_PATH = PROCESSED_DIR / "X_train_encoded.npz"
TEST_SPARSE_PATH = PROCESSED_DIR / "X_test_encoded.npz"
TARGET_PATH = PROCESSED_DIR / "y_train.npy"
TRAIN_IDS_PATH = PROCESSED_DIR / "train_ids.npy"
TEST_IDS_PATH = PROCESSED_DIR / "test_ids.npy"

ENCODER_PATH = ARTIFACTS_DIR / "one_hot_encoder.pkl"
FEATURE_NAMES_PATH = ARTIFACTS_DIR / "encoded_feature_names.json"
SCHEMA_PATH = ARTIFACTS_DIR / "encoding_schema.json"

COLUMN_REPORT_PATH = REPORTS_DIR / "01_column_types.csv"
CATEGORY_REPORT_PATH = REPORTS_DIR / "02_category_summary.csv"
FEATURE_REPORT_PATH = REPORTS_DIR / "03_encoded_features.csv"
DATASET_REPORT_PATH = REPORTS_DIR / "04_dataset_summary.csv"
JSON_REPORT_PATH = REPORTS_DIR / "05_encoding_report.json"

LOG_PATH = LOGS_DIR / "07_categorical_encoding_v2.log"

TARGET_COLUMN = "SalePrice"
ID_COLUMN = "Id"

SAVE_DENSE_CSV = False
MAX_DENSE_CELLS = 20_000_000


# =============================================================================
# Data classes
# =============================================================================

@dataclass
class CategoryRecord:
    column: str
    train_unique: int
    test_unique: int
    combined_unique: int
    unseen_in_test_count: int
    unseen_in_test_values: list[str]


@dataclass
class ValidationRecord:
    check: str
    passed: bool
    details: str


# =============================================================================
# Logging and directories
# =============================================================================

def prepare_directories() -> None:
    for directory in (
        PROCESSED_DIR,
        REPORTS_DIR,
        ARTIFACTS_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("categorical_encoding")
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
# JSON sanitizer
# =============================================================================

def sanitize_json(value: Any) -> Any:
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

    if value is pd.NA:
        return None

    return value


# =============================================================================
# Input loading and validation
# =============================================================================

def validate_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required input file not found: {path}")

    if not path.is_file():
        raise ValueError(f"Expected a file but found: {path}")


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    validate_file(TRAIN_INPUT_PATH)
    validate_file(TEST_INPUT_PATH)

    train_df = pd.read_csv(TRAIN_INPUT_PATH, low_memory=False)
    test_df = pd.read_csv(TEST_INPUT_PATH, low_memory=False)

    validate_input_schema(train_df, test_df)

    return train_df, test_df


def validate_input_schema(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    if train_df.empty:
        raise ValueError("Training dataset is empty.")

    if test_df.empty:
        raise ValueError("Test dataset is empty.")

    if TARGET_COLUMN not in train_df.columns:
        raise ValueError(
            f"Training dataset must contain '{TARGET_COLUMN}'."
        )

    if TARGET_COLUMN in test_df.columns:
        raise ValueError(
            f"Test dataset must not contain '{TARGET_COLUMN}'."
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
            "Train/test feature schema mismatch before encoding.\n"
            f"Missing in test: {missing_in_test}\n"
            f"Extra in test: {extra_in_test}"
        )

    if train_df.drop(
        columns=[TARGET_COLUMN],
        errors="ignore",
    ).isna().sum().sum() != 0:
        raise ValueError(
            "Training features contain missing values. "
            "Run Steps 5 and 6 successfully first."
        )

    if test_df.isna().sum().sum() != 0:
        raise ValueError(
            "Test features contain missing values. "
            "Run Steps 5 and 6 successfully first."
        )

    if ID_COLUMN in train_df.columns:
        if train_df[ID_COLUMN].duplicated().any():
            raise ValueError("Duplicate train IDs detected.")

    if ID_COLUMN in test_df.columns:
        if test_df[ID_COLUMN].duplicated().any():
            raise ValueError("Duplicate test IDs detected.")


# =============================================================================
# Encoder creation
# =============================================================================

def create_encoder() -> OneHotEncoder:
    """
    Compatible with modern scikit-learn versions.

    handle_unknown='ignore' guarantees that categories present only in the
    test or future inference data do not crash transformation.
    """
    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True,
            dtype=np.float32,
        )
    except TypeError:
        # Compatibility with older scikit-learn versions.
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=True,
            dtype=np.float32,
        )


# =============================================================================
# Column discovery and reports
# =============================================================================

def discover_columns(
    train_features: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    categorical_columns = (
        train_features.select_dtypes(
            include=["object", "category", "bool"],
        )
        .columns
        .tolist()
    )

    numeric_columns = [
        column
        for column in train_features.columns
        if column not in categorical_columns
    ]

    return numeric_columns, categorical_columns


def build_category_records(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    categorical_columns: list[str],
) -> list[CategoryRecord]:
    records: list[CategoryRecord] = []

    for column in categorical_columns:
        train_values = {
            str(value)
            for value in train_df[column].dropna().unique()
        }
        test_values = {
            str(value)
            for value in test_df[column].dropna().unique()
        }

        unseen = sorted(test_values - train_values)

        records.append(
            CategoryRecord(
                column=column,
                train_unique=len(train_values),
                test_unique=len(test_values),
                combined_unique=len(train_values | test_values),
                unseen_in_test_count=len(unseen),
                unseen_in_test_values=unseen,
            )
        )

    return records


# =============================================================================
# Encoding
# =============================================================================

def encode_datasets(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[
    sparse.csr_matrix,
    sparse.csr_matrix,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    OneHotEncoder,
    list[str],
    list[str],
    list[str],
]:
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.float64)

    train_ids = (
        train_df[ID_COLUMN].to_numpy()
        if ID_COLUMN in train_df.columns
        else np.arange(len(train_df))
    )

    test_ids = (
        test_df[ID_COLUMN].to_numpy()
        if ID_COLUMN in test_df.columns
        else np.arange(len(test_df))
    )

    drop_columns = [TARGET_COLUMN]

    if ID_COLUMN in train_df.columns:
        drop_columns.append(ID_COLUMN)

    train_features = train_df.drop(
        columns=drop_columns,
        errors="ignore",
    ).copy()

    test_features = test_df.drop(
        columns=[ID_COLUMN],
        errors="ignore",
    ).copy()

    numeric_columns, categorical_columns = discover_columns(
        train_features
    )

    if ID_COLUMN in numeric_columns or ID_COLUMN in categorical_columns:
        raise ValueError(
            "Internal validation failed: ID column must not be encoded."
        )

    numeric_train = train_features[
        numeric_columns
    ].astype(np.float32)

    numeric_test = test_features[
        numeric_columns
    ].astype(np.float32)

    numeric_train_matrix = sparse.csr_matrix(
        numeric_train.to_numpy()
    )
    numeric_test_matrix = sparse.csr_matrix(
        numeric_test.to_numpy()
    )

    encoder = create_encoder()

    if categorical_columns:
        categorical_train_matrix = encoder.fit_transform(
            train_features[categorical_columns]
        )
        categorical_test_matrix = encoder.transform(
            test_features[categorical_columns]
        )

        categorical_feature_names = (
            encoder.get_feature_names_out(
                categorical_columns
            ).tolist()
        )

        X_train = sparse.hstack(
            [
                numeric_train_matrix,
                categorical_train_matrix,
            ],
            format="csr",
            dtype=np.float32,
        )

        X_test = sparse.hstack(
            [
                numeric_test_matrix,
                categorical_test_matrix,
            ],
            format="csr",
            dtype=np.float32,
        )
    else:
        categorical_feature_names = []
        X_train = numeric_train_matrix
        X_test = numeric_test_matrix

    feature_names = (
        numeric_columns + categorical_feature_names
    )

    return (
        X_train,
        X_test,
        y_train,
        train_ids,
        test_ids,
        encoder,
        feature_names,
        numeric_columns,
        categorical_columns,
    )


# =============================================================================
# Validation
# =============================================================================

def validate_encoded_outputs(
    X_train: sparse.csr_matrix,
    X_test: sparse.csr_matrix,
    y_train: np.ndarray,
    train_rows: int,
    test_rows: int,
    feature_names: list[str],
) -> list[ValidationRecord]:
    records = [
        ValidationRecord(
            check="train_row_count",
            passed=X_train.shape[0] == train_rows,
            details=(
                f"expected={train_rows}, actual={X_train.shape[0]}"
            ),
        ),
        ValidationRecord(
            check="test_row_count",
            passed=X_test.shape[0] == test_rows,
            details=(
                f"expected={test_rows}, actual={X_test.shape[0]}"
            ),
        ),
        ValidationRecord(
            check="target_row_count",
            passed=len(y_train) == train_rows,
            details=(
                f"expected={train_rows}, actual={len(y_train)}"
            ),
        ),
        ValidationRecord(
            check="train_test_feature_count_match",
            passed=X_train.shape[1] == X_test.shape[1],
            details=(
                f"train={X_train.shape[1]}, "
                f"test={X_test.shape[1]}"
            ),
        ),
        ValidationRecord(
            check="feature_name_count",
            passed=len(feature_names) == X_train.shape[1],
            details=(
                f"names={len(feature_names)}, "
                f"matrix={X_train.shape[1]}"
            ),
        ),
        ValidationRecord(
            check="unique_feature_names",
            passed=len(feature_names) == len(set(feature_names)),
            details=(
                f"total={len(feature_names)}, "
                f"unique={len(set(feature_names))}"
            ),
        ),
        ValidationRecord(
            check="train_no_nan",
            passed=not np.isnan(X_train.data).any(),
            details=f"stored_values={X_train.nnz}",
        ),
        ValidationRecord(
            check="test_no_nan",
            passed=not np.isnan(X_test.data).any(),
            details=f"stored_values={X_test.nnz}",
        ),
        ValidationRecord(
            check="train_no_infinity",
            passed=not np.isinf(X_train.data).any(),
            details=f"stored_values={X_train.nnz}",
        ),
        ValidationRecord(
            check="test_no_infinity",
            passed=not np.isinf(X_test.data).any(),
            details=f"stored_values={X_test.nnz}",
        ),
    ]

    failed = [record for record in records if not record.passed]

    if failed:
        details = "\n".join(
            f"{record.check}: {record.details}"
            for record in failed
        )
        raise ValueError(
            "Encoded output validation failed:\n"
            f"{details}"
        )

    return records


# =============================================================================
# Saving outputs
# =============================================================================

def save_sparse_outputs(
    X_train: sparse.csr_matrix,
    X_test: sparse.csr_matrix,
    y_train: np.ndarray,
    train_ids: np.ndarray,
    test_ids: np.ndarray,
) -> None:
    sparse.save_npz(TRAIN_SPARSE_PATH, X_train)
    sparse.save_npz(TEST_SPARSE_PATH, X_test)

    np.save(TARGET_PATH, y_train)
    np.save(TRAIN_IDS_PATH, train_ids)
    np.save(TEST_IDS_PATH, test_ids)


def save_dense_csv_outputs(
    X_train: sparse.csr_matrix,
    X_test: sparse.csr_matrix,
    y_train: np.ndarray,
    train_ids: np.ndarray,
    test_ids: np.ndarray,
    feature_names: list[str],
    logger: logging.Logger,
) -> bool:
    total_cells = (
        X_train.shape[0] * X_train.shape[1]
        + X_test.shape[0] * X_test.shape[1]
    )

    if not SAVE_DENSE_CSV:
        logger.info("Dense CSV saving disabled by configuration.")
        return False

    if total_cells > MAX_DENSE_CELLS:
        logger.warning(
            "Dense CSV skipped because total cells %s exceed limit %s.",
            total_cells,
            MAX_DENSE_CELLS,
        )
        return False

    train_encoded_df = pd.DataFrame.sparse.from_spmatrix(
        X_train,
        columns=feature_names,
    )
    test_encoded_df = pd.DataFrame.sparse.from_spmatrix(
        X_test,
        columns=feature_names,
    )

    train_encoded_df.insert(0, ID_COLUMN, train_ids)
    train_encoded_df[TARGET_COLUMN] = y_train

    test_encoded_df.insert(0, ID_COLUMN, test_ids)

    train_encoded_df.to_csv(
        TRAIN_ENCODED_CSV_PATH,
        index=False,
    )
    test_encoded_df.to_csv(
        TEST_ENCODED_CSV_PATH,
        index=False,
    )

    return True


def save_encoder_artifacts(
    encoder: OneHotEncoder,
    feature_names: list[str],
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> None:
    with ENCODER_PATH.open("wb") as file:
        pickle.dump(encoder, file)

    with FEATURE_NAMES_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            feature_names,
            file,
            indent=4,
            ensure_ascii=False,
        )

    schema = {
        "target_column": TARGET_COLUMN,
        "id_column": ID_COLUMN,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "feature_names": feature_names,
        "feature_count": len(feature_names),
    }

    with SCHEMA_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            sanitize_json(schema),
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )


# =============================================================================
# Reports
# =============================================================================

def save_reports(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    X_train: sparse.csr_matrix,
    X_test: sparse.csr_matrix,
    numeric_columns: list[str],
    categorical_columns: list[str],
    feature_names: list[str],
    category_records: list[CategoryRecord],
    validation_records: list[ValidationRecord],
    dense_csv_saved: bool,
) -> None:
    column_rows = []

    for column in numeric_columns:
        column_rows.append(
            {
                "Column": column,
                "ColumnType": "Numeric",
                "TrainDataType": str(train_df[column].dtype),
                "TrainUnique": int(train_df[column].nunique()),
                "TestUnique": int(test_df[column].nunique()),
            }
        )

    for column in categorical_columns:
        column_rows.append(
            {
                "Column": column,
                "ColumnType": "Categorical",
                "TrainDataType": str(train_df[column].dtype),
                "TrainUnique": int(train_df[column].nunique()),
                "TestUnique": int(test_df[column].nunique()),
            }
        )

    pd.DataFrame(column_rows).to_csv(
        COLUMN_REPORT_PATH,
        index=False,
    )

    category_rows = []

    for record in category_records:
        row = asdict(record)
        row["unseen_in_test_values"] = " | ".join(
            record.unseen_in_test_values
        )
        category_rows.append(row)

    pd.DataFrame(category_rows).to_csv(
        CATEGORY_REPORT_PATH,
        index=False,
    )

    feature_report = pd.DataFrame(
        {
            "FeatureIndex": range(len(feature_names)),
            "FeatureName": feature_names,
            "FeatureOrigin": [
                (
                    "Numeric"
                    if feature in numeric_columns
                    else "OneHotEncoded"
                )
                for feature in feature_names
            ],
        }
    )

    feature_report.to_csv(
        FEATURE_REPORT_PATH,
        index=False,
    )

    density_train = (
        X_train.nnz
        / (X_train.shape[0] * X_train.shape[1])
    )
    density_test = (
        X_test.nnz
        / (X_test.shape[0] * X_test.shape[1])
    )

    summary_df = pd.DataFrame(
        {
            "Metric": [
                "TrainRows",
                "TestRows",
                "OriginalFeatureColumns",
                "NumericColumns",
                "CategoricalColumns",
                "EncodedFeatureColumns",
                "TrainNonZeroValues",
                "TestNonZeroValues",
                "TrainDensity",
                "TestDensity",
                "DenseCSVSaved",
            ],
            "Value": [
                train_df.shape[0],
                test_df.shape[0],
                train_df.shape[1] - 1,
                len(numeric_columns),
                len(categorical_columns),
                len(feature_names),
                X_train.nnz,
                X_test.nnz,
                density_train,
                density_test,
                dense_csv_saved,
            ],
        }
    )

    summary_df.to_csv(
        DATASET_REPORT_PATH,
        index=False,
    )

    report = {
        "version": "2.0",
        "strategy": {
            "categorical": "OneHotEncoder",
            "handle_unknown": "ignore",
            "output_dtype": "float32",
            "sparse_output": True,
        },
        "input": {
            "train_path": str(TRAIN_INPUT_PATH),
            "test_path": str(TEST_INPUT_PATH),
            "train_shape": list(train_df.shape),
            "test_shape": list(test_df.shape),
        },
        "columns": {
            "numeric_count": len(numeric_columns),
            "categorical_count": len(categorical_columns),
            "numeric_columns": numeric_columns,
            "categorical_columns": categorical_columns,
        },
        "output": {
            "train_sparse_path": str(TRAIN_SPARSE_PATH),
            "test_sparse_path": str(TEST_SPARSE_PATH),
            "target_path": str(TARGET_PATH),
            "feature_count": len(feature_names),
            "train_shape": list(X_train.shape),
            "test_shape": list(X_test.shape),
            "train_density": density_train,
            "test_density": density_test,
            "dense_csv_saved": dense_csv_saved,
        },
        "category_analysis": [
            asdict(record)
            for record in category_records
        ],
        "validation": [
            asdict(record)
            for record in validation_records
        ],
    }

    with JSON_REPORT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            sanitize_json(report),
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
    logger.info("HOUSE PRICES - CATEGORICAL ENCODING PIPELINE V2")
    logger.info("=" * 80)

    train_df, test_df = load_datasets()

    logger.info("Train shape before encoding: %s", train_df.shape)
    logger.info("Test shape before encoding: %s", test_df.shape)

    (
        X_train,
        X_test,
        y_train,
        train_ids,
        test_ids,
        encoder,
        feature_names,
        numeric_columns,
        categorical_columns,
    ) = encode_datasets(train_df, test_df)

    category_records = build_category_records(
        train_df,
        test_df,
        categorical_columns,
    )

    validation_records = validate_encoded_outputs(
        X_train,
        X_test,
        y_train,
        train_rows=len(train_df),
        test_rows=len(test_df),
        feature_names=feature_names,
    )

    save_sparse_outputs(
        X_train,
        X_test,
        y_train,
        train_ids,
        test_ids,
    )

    dense_csv_saved = save_dense_csv_outputs(
        X_train,
        X_test,
        y_train,
        train_ids,
        test_ids,
        feature_names,
        logger,
    )

    save_encoder_artifacts(
        encoder,
        feature_names,
        numeric_columns,
        categorical_columns,
    )

    save_reports(
        train_df,
        test_df,
        X_train,
        X_test,
        numeric_columns,
        categorical_columns,
        feature_names,
        category_records,
        validation_records,
        dense_csv_saved,
    )

    unseen_columns = sum(
        record.unseen_in_test_count > 0
        for record in category_records
    )

    logger.info("Numeric columns: %s", len(numeric_columns))
    logger.info(
        "Categorical columns: %s",
        len(categorical_columns),
    )
    logger.info(
        "Encoded feature columns: %s",
        len(feature_names),
    )
    logger.info("Encoded train shape: %s", X_train.shape)
    logger.info("Encoded test shape: %s", X_test.shape)
    logger.info(
        "Categorical columns with unseen test values: %s",
        unseen_columns,
    )
    logger.info("Sparse train saved to: %s", TRAIN_SPARSE_PATH)
    logger.info("Sparse test saved to: %s", TEST_SPARSE_PATH)
    logger.info("Encoder saved to: %s", ENCODER_PATH)
    logger.info("Validation: PASSED")
    logger.info(
        "Execution time: %.2f seconds",
        time.perf_counter() - start_time,
    )
    logger.info("=" * 80)


if __name__ == "__main__":
    main()