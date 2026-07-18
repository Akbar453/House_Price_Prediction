from __future__ import annotations

import json
import logging
import pickle
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.preprocessing import StandardScaler


# =============================================================================
# Configuration
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ENCODING_ROOT = PROJECT_ROOT / "outputs" / "encoding"
ENCODED_DIR = ENCODING_ROOT / "processed"
ENCODING_ARTIFACTS_DIR = ENCODING_ROOT / "artifacts"

TRAIN_INPUT_PATH = ENCODED_DIR / "X_train_encoded.npz"
TEST_INPUT_PATH = ENCODED_DIR / "X_test_encoded.npz"
TARGET_INPUT_PATH = ENCODED_DIR / "y_train.npy"
TRAIN_IDS_INPUT_PATH = ENCODED_DIR / "train_ids.npy"
TEST_IDS_INPUT_PATH = ENCODED_DIR / "test_ids.npy"
SCHEMA_INPUT_PATH = ENCODING_ARTIFACTS_DIR / "encoding_schema.json"
FEATURE_NAMES_INPUT_PATH = (
    ENCODING_ARTIFACTS_DIR / "encoded_feature_names.json"
)

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "scaling"
PROCESSED_DIR = OUTPUT_ROOT / "processed"
ARTIFACTS_DIR = OUTPUT_ROOT / "artifacts"
REPORTS_DIR = OUTPUT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"

TRAIN_OUTPUT_PATH = PROCESSED_DIR / "X_train_scaled.npz"
TEST_OUTPUT_PATH = PROCESSED_DIR / "X_test_scaled.npz"
TARGET_OUTPUT_PATH = PROCESSED_DIR / "y_train.npy"
TRAIN_IDS_OUTPUT_PATH = PROCESSED_DIR / "train_ids.npy"
TEST_IDS_OUTPUT_PATH = PROCESSED_DIR / "test_ids.npy"

SCALER_PATH = ARTIFACTS_DIR / "numeric_standard_scaler.pkl"
SCALING_SCHEMA_PATH = ARTIFACTS_DIR / "scaling_schema.json"

FEATURE_REPORT_PATH = REPORTS_DIR / "01_scaling_features.csv"
VALIDATION_REPORT_PATH = REPORTS_DIR / "02_validation.csv"
JSON_REPORT_PATH = REPORTS_DIR / "03_scaling_report.json"

LOG_PATH = LOGS_DIR / "08_feature_scaling.log"

SCALER_WITH_MEAN = False
SCALER_WITH_STD = True


# =============================================================================
# Data classes
# =============================================================================

@dataclass
class ValidationRecord:
    check: str
    passed: bool
    details: str


# =============================================================================
# Directories and logging
# =============================================================================

def prepare_directories() -> None:
    for directory in (
        PROCESSED_DIR,
        ARTIFACTS_DIR,
        REPORTS_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("feature_scaling")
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
# JSON helper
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

    return value


# =============================================================================
# Input loading
# =============================================================================

def validate_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Required input file not found: {path}"
        )

    if not path.is_file():
        raise ValueError(f"Expected file but found: {path}")


def load_json(path: Path) -> Any:
    validate_file(path)

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_inputs() -> tuple[
    sparse.csr_matrix,
    sparse.csr_matrix,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, Any],
    list[str],
]:
    for path in (
        TRAIN_INPUT_PATH,
        TEST_INPUT_PATH,
        TARGET_INPUT_PATH,
        TRAIN_IDS_INPUT_PATH,
        TEST_IDS_INPUT_PATH,
        SCHEMA_INPUT_PATH,
        FEATURE_NAMES_INPUT_PATH,
    ):
        validate_file(path)

    X_train = sparse.load_npz(TRAIN_INPUT_PATH).tocsr()
    X_test = sparse.load_npz(TEST_INPUT_PATH).tocsr()

    y_train = np.load(TARGET_INPUT_PATH, allow_pickle=False)
    train_ids = np.load(TRAIN_IDS_INPUT_PATH, allow_pickle=False)
    test_ids = np.load(TEST_IDS_INPUT_PATH, allow_pickle=False)

    schema = load_json(SCHEMA_INPUT_PATH)
    feature_names = load_json(FEATURE_NAMES_INPUT_PATH)

    validate_inputs(
        X_train,
        X_test,
        y_train,
        train_ids,
        test_ids,
        schema,
        feature_names,
    )

    return (
        X_train,
        X_test,
        y_train,
        train_ids,
        test_ids,
        schema,
        feature_names,
    )


def validate_inputs(
    X_train: sparse.csr_matrix,
    X_test: sparse.csr_matrix,
    y_train: np.ndarray,
    train_ids: np.ndarray,
    test_ids: np.ndarray,
    schema: dict[str, Any],
    feature_names: list[str],
) -> None:
    if X_train.shape[0] == 0 or X_train.shape[1] == 0:
        raise ValueError("Encoded train matrix is empty.")

    if X_test.shape[0] == 0 or X_test.shape[1] == 0:
        raise ValueError("Encoded test matrix is empty.")

    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError(
            "Train/test encoded feature counts do not match."
        )

    if len(y_train) != X_train.shape[0]:
        raise ValueError(
            "Target row count does not match train matrix."
        )

    if len(train_ids) != X_train.shape[0]:
        raise ValueError(
            "Train ID count does not match train matrix."
        )

    if len(test_ids) != X_test.shape[0]:
        raise ValueError(
            "Test ID count does not match test matrix."
        )

    if len(feature_names) != X_train.shape[1]:
        raise ValueError(
            "Feature-name count does not match matrix columns."
        )

    numeric_columns = schema.get("numeric_columns", [])

    if not isinstance(numeric_columns, list):
        raise ValueError(
            "encoding_schema.json has invalid numeric_columns."
        )

    if len(numeric_columns) > X_train.shape[1]:
        raise ValueError(
            "Numeric feature count exceeds encoded feature count."
        )

    if np.isnan(X_train.data).any():
        raise ValueError("Encoded train matrix contains NaN.")

    if np.isnan(X_test.data).any():
        raise ValueError("Encoded test matrix contains NaN.")

    if np.isinf(X_train.data).any():
        raise ValueError("Encoded train matrix contains infinity.")

    if np.isinf(X_test.data).any():
        raise ValueError("Encoded test matrix contains infinity.")


# =============================================================================
# Scaling
# =============================================================================

def scale_numeric_features(
    X_train: sparse.csr_matrix,
    X_test: sparse.csr_matrix,
    numeric_feature_count: int,
) -> tuple[
    sparse.csr_matrix,
    sparse.csr_matrix,
    StandardScaler,
]:
    if numeric_feature_count <= 0:
        scaler = StandardScaler(
            with_mean=SCALER_WITH_MEAN,
            with_std=SCALER_WITH_STD,
        )
        return X_train.copy(), X_test.copy(), scaler

    train_numeric = X_train[:, :numeric_feature_count]
    test_numeric = X_test[:, :numeric_feature_count]

    train_categorical = X_train[:, numeric_feature_count:]
    test_categorical = X_test[:, numeric_feature_count:]

    scaler = StandardScaler(
        with_mean=SCALER_WITH_MEAN,
        with_std=SCALER_WITH_STD,
        copy=True,
    )

    scaled_train_numeric = scaler.fit_transform(
        train_numeric
    )
    scaled_test_numeric = scaler.transform(
        test_numeric
    )

    X_train_scaled = sparse.hstack(
        [
            scaled_train_numeric,
            train_categorical,
        ],
        format="csr",
        dtype=np.float32,
    )

    X_test_scaled = sparse.hstack(
        [
            scaled_test_numeric,
            test_categorical,
        ],
        format="csr",
        dtype=np.float32,
    )

    return X_train_scaled, X_test_scaled, scaler


# =============================================================================
# Validation
# =============================================================================

def validate_scaled_outputs(
    X_train_before: sparse.csr_matrix,
    X_test_before: sparse.csr_matrix,
    X_train_after: sparse.csr_matrix,
    X_test_after: sparse.csr_matrix,
    numeric_feature_count: int,
) -> list[ValidationRecord]:
    records = [
        ValidationRecord(
            check="train_shape_preserved",
            passed=X_train_before.shape == X_train_after.shape,
            details=(
                f"before={X_train_before.shape}, "
                f"after={X_train_after.shape}"
            ),
        ),
        ValidationRecord(
            check="test_shape_preserved",
            passed=X_test_before.shape == X_test_after.shape,
            details=(
                f"before={X_test_before.shape}, "
                f"after={X_test_after.shape}"
            ),
        ),
        ValidationRecord(
            check="train_no_nan",
            passed=not np.isnan(X_train_after.data).any(),
            details=f"stored_values={X_train_after.nnz}",
        ),
        ValidationRecord(
            check="test_no_nan",
            passed=not np.isnan(X_test_after.data).any(),
            details=f"stored_values={X_test_after.nnz}",
        ),
        ValidationRecord(
            check="train_no_infinity",
            passed=not np.isinf(X_train_after.data).any(),
            details=f"stored_values={X_train_after.nnz}",
        ),
        ValidationRecord(
            check="test_no_infinity",
            passed=not np.isinf(X_test_after.data).any(),
            details=f"stored_values={X_test_after.nnz}",
        ),
    ]

    if X_train_before.shape[1] > numeric_feature_count:
        categorical_before = X_train_before[
            :,
            numeric_feature_count:,
        ]
        categorical_after = X_train_after[
            :,
            numeric_feature_count:,
        ]

        categorical_difference = (
            categorical_before != categorical_after
        ).nnz

        records.append(
            ValidationRecord(
                check="one_hot_features_unchanged",
                passed=categorical_difference == 0,
                details=(
                    f"different_values={categorical_difference}"
                ),
            )
        )

    failed = [
        record
        for record in records
        if not record.passed
    ]

    if failed:
        failed_text = "\n".join(
            f"{record.check}: {record.details}"
            for record in failed
        )

        raise ValueError(
            "Scaling validation failed:\n"
            f"{failed_text}"
        )

    return records


# =============================================================================
# Saving outputs and reports
# =============================================================================

def save_outputs(
    X_train_scaled: sparse.csr_matrix,
    X_test_scaled: sparse.csr_matrix,
    y_train: np.ndarray,
    train_ids: np.ndarray,
    test_ids: np.ndarray,
    scaler: StandardScaler,
) -> None:
    sparse.save_npz(
        TRAIN_OUTPUT_PATH,
        X_train_scaled,
    )
    sparse.save_npz(
        TEST_OUTPUT_PATH,
        X_test_scaled,
    )

    np.save(TARGET_OUTPUT_PATH, y_train)
    np.save(TRAIN_IDS_OUTPUT_PATH, train_ids)
    np.save(TEST_IDS_OUTPUT_PATH, test_ids)

    with SCALER_PATH.open("wb") as file:
        pickle.dump(scaler, file)


def save_reports(
    schema: dict[str, Any],
    feature_names: list[str],
    scaler: StandardScaler,
    X_train_before: sparse.csr_matrix,
    X_test_before: sparse.csr_matrix,
    X_train_after: sparse.csr_matrix,
    X_test_after: sparse.csr_matrix,
    validation_records: list[ValidationRecord],
) -> None:
    numeric_columns = schema.get("numeric_columns", [])
    numeric_feature_count = len(numeric_columns)

    scale_values = (
        scaler.scale_
        if hasattr(scaler, "scale_")
        else np.array([])
    )

    mean_values = (
        scaler.mean_
        if hasattr(scaler, "mean_")
        else np.array([])
    )

    variance_values = (
        scaler.var_
        if hasattr(scaler, "var_")
        else np.array([])
    )

    feature_rows = []

    for index, feature_name in enumerate(feature_names):
        is_numeric = index < numeric_feature_count

        feature_rows.append(
            {
                "FeatureIndex": index,
                "FeatureName": feature_name,
                "FeatureType": (
                    "NumericScaled"
                    if is_numeric
                    else "OneHotUnchanged"
                ),
                "Mean": (
                    mean_values[index]
                    if is_numeric and index < len(mean_values)
                    else None
                ),
                "Variance": (
                    variance_values[index]
                    if is_numeric and index < len(variance_values)
                    else None
                ),
                "Scale": (
                    scale_values[index]
                    if is_numeric and index < len(scale_values)
                    else None
                ),
            }
        )

    import pandas as pd

    pd.DataFrame(feature_rows).to_csv(
        FEATURE_REPORT_PATH,
        index=False,
    )

    pd.DataFrame(
        [asdict(record) for record in validation_records]
    ).to_csv(
        VALIDATION_REPORT_PATH,
        index=False,
    )

    scaling_schema = {
        "version": "1.0",
        "scaler": "StandardScaler",
        "with_mean": SCALER_WITH_MEAN,
        "with_std": SCALER_WITH_STD,
        "numeric_feature_count": numeric_feature_count,
        "categorical_feature_count": (
            len(feature_names) - numeric_feature_count
        ),
        "feature_names": feature_names,
        "numeric_columns": numeric_columns,
        "input_train_shape": list(X_train_before.shape),
        "input_test_shape": list(X_test_before.shape),
        "output_train_shape": list(X_train_after.shape),
        "output_test_shape": list(X_test_after.shape),
    }

    with SCALING_SCHEMA_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            sanitize_json(scaling_schema),
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    report = {
        "version": "1.0",
        "strategy": (
            "Scale numeric features only; "
            "leave one-hot features unchanged."
        ),
        "scaler": {
            "name": "StandardScaler",
            "with_mean": SCALER_WITH_MEAN,
            "with_std": SCALER_WITH_STD,
        },
        "input": {
            "train_path": str(TRAIN_INPUT_PATH),
            "test_path": str(TEST_INPUT_PATH),
            "train_shape": list(X_train_before.shape),
            "test_shape": list(X_test_before.shape),
        },
        "output": {
            "train_path": str(TRAIN_OUTPUT_PATH),
            "test_path": str(TEST_OUTPUT_PATH),
            "train_shape": list(X_train_after.shape),
            "test_shape": list(X_test_after.shape),
            "scaler_path": str(SCALER_PATH),
        },
        "columns": {
            "numeric_count": numeric_feature_count,
            "one_hot_count": (
                len(feature_names) - numeric_feature_count
            ),
        },
        "validation": [
            asdict(record)
            for record in validation_records
        ],
        "note": (
            "Tree-based models such as Decision Tree and XGBoost "
            "do not require scaling. Scaled outputs are retained for "
            "linear, distance-based and comparison models."
        ),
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
    logger.info("HOUSE PRICES - FEATURE SCALING PIPELINE")
    logger.info("=" * 80)

    (
        X_train,
        X_test,
        y_train,
        train_ids,
        test_ids,
        schema,
        feature_names,
    ) = load_inputs()

    numeric_columns = schema.get("numeric_columns", [])
    numeric_feature_count = len(numeric_columns)
    one_hot_feature_count = (
        X_train.shape[1] - numeric_feature_count
    )

    logger.info("Encoded train shape: %s", X_train.shape)
    logger.info("Encoded test shape: %s", X_test.shape)
    logger.info(
        "Numeric features to scale: %s",
        numeric_feature_count,
    )
    logger.info(
        "One-hot features unchanged: %s",
        one_hot_feature_count,
    )

    (
        X_train_scaled,
        X_test_scaled,
        scaler,
    ) = scale_numeric_features(
        X_train,
        X_test,
        numeric_feature_count,
    )

    validation_records = validate_scaled_outputs(
        X_train,
        X_test,
        X_train_scaled,
        X_test_scaled,
        numeric_feature_count,
    )

    save_outputs(
        X_train_scaled,
        X_test_scaled,
        y_train,
        train_ids,
        test_ids,
        scaler,
    )

    save_reports(
        schema,
        feature_names,
        scaler,
        X_train,
        X_test,
        X_train_scaled,
        X_test_scaled,
        validation_records,
    )

    logger.info(
        "Scaled train shape: %s",
        X_train_scaled.shape,
    )
    logger.info(
        "Scaled test shape: %s",
        X_test_scaled.shape,
    )
    logger.info(
        "Scaled train saved to: %s",
        TRAIN_OUTPUT_PATH,
    )
    logger.info(
        "Scaled test saved to: %s",
        TEST_OUTPUT_PATH,
    )
    logger.info("Scaler saved to: %s", SCALER_PATH)
    logger.info("Validation: PASSED")
    logger.info(
        "Execution time: %.2f seconds",
        time.perf_counter() - start_time,
    )
    logger.info("=" * 80)


if __name__ == "__main__":
    main()