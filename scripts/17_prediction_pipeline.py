from __future__ import annotations

import json
import logging
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse


# =============================================================================
# Configuration
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_BUNDLE_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "model_package"
    / "house_prices_xgboost_bundle"
)

MODEL_PATH = (
    MODEL_BUNDLE_DIR
    / "model"
    / "house_prices_xgboost.pkl"
)

MANIFEST_PATH = (
    MODEL_BUNDLE_DIR
    / "metadata"
    / "model_manifest.json"
)

FEATURE_NAMES_PATH = (
    MODEL_BUNDLE_DIR
    / "schema"
    / "encoded_feature_names.json"
)

ENCODING_ROOT = PROJECT_ROOT / "outputs" / "encoding"
ENCODED_DIR = ENCODING_ROOT / "processed"

TEST_MATRIX_PATH = ENCODED_DIR / "X_test_encoded.npz"
TEST_IDS_PATH = ENCODED_DIR / "test_ids.npy"

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "prediction_pipeline"
PREDICTIONS_DIR = OUTPUT_ROOT / "predictions"
REPORTS_DIR = OUTPUT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"

PREDICTIONS_PATH = (
    PREDICTIONS_DIR / "test_predictions.csv"
)
PREDICTIONS_NUMPY_PATH = (
    PREDICTIONS_DIR / "test_predictions.npy"
)
SUMMARY_PATH = (
    REPORTS_DIR / "prediction_summary.json"
)
VALIDATION_PATH = (
    REPORTS_DIR / "prediction_validation.csv"
)
LOG_PATH = LOGS_DIR / "17_prediction_pipeline.log"

ID_COLUMN = "Id"
TARGET_COLUMN = "SalePrice"
MINIMUM_ALLOWED_PREDICTION = 0.0


# =============================================================================
# Setup
# =============================================================================

def prepare_directories() -> None:
    for directory in (
        PREDICTIONS_DIR,
        REPORTS_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("prediction_pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(
        LOG_PATH,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


# =============================================================================
# Helpers
# =============================================================================

def validate_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Required input file not found: {path}"
        )

    if not path.is_file():
        raise ValueError(
            f"Expected a file but found: {path}"
        )


def load_json(path: Path) -> Any:
    validate_file(path)

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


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
        return [
            sanitize_json(item)
            for item in value.tolist()
        ]

    if isinstance(value, (np.bool_, bool)):
        return bool(value)

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return (
            None
            if np.isnan(value)
            else float(value)
        )

    if isinstance(value, float):
        return (
            None
            if np.isnan(value)
            else value
        )

    return value


# =============================================================================
# Loading
# =============================================================================

def load_model_artifact() -> tuple[
    Any,
    bool,
    list[str],
    dict[str, Any],
]:
    for path in (
        MODEL_PATH,
        MANIFEST_PATH,
        FEATURE_NAMES_PATH,
    ):
        validate_file(path)

    with MODEL_PATH.open("rb") as file:
        artifact = pickle.load(file)

    if not isinstance(artifact, dict):
        raise ValueError(
            "Model artifact must contain a dictionary."
        )

    required_keys = {
        "model",
        "use_log_target",
        "feature_names",
    }

    missing_keys = required_keys - set(artifact)

    if missing_keys:
        raise ValueError(
            f"Model artifact is missing keys: "
            f"{sorted(missing_keys)}"
        )

    model = artifact["model"]
    use_log_target = bool(
        artifact["use_log_target"]
    )
    artifact_feature_names = artifact[
        "feature_names"
    ]

    manifest = load_json(MANIFEST_PATH)
    packaged_feature_names = load_json(
        FEATURE_NAMES_PATH
    )

    if not hasattr(model, "predict"):
        raise TypeError(
            "Loaded model does not provide predict()."
        )

    if not isinstance(
        artifact_feature_names,
        list,
    ):
        raise TypeError(
            "Artifact feature names must be a list."
        )

    if artifact_feature_names != packaged_feature_names:
        raise ValueError(
            "Model feature names do not match packaged schema."
        )

    expected_feature_count = manifest.get(
        "feature_count"
    )

    if expected_feature_count != len(
        packaged_feature_names
    ):
        raise ValueError(
            "Manifest feature count does not match schema."
        )

    return (
        model,
        use_log_target,
        packaged_feature_names,
        manifest,
    )


def load_test_data() -> tuple[
    sparse.csr_matrix,
    np.ndarray,
]:
    for path in (
        TEST_MATRIX_PATH,
        TEST_IDS_PATH,
    ):
        validate_file(path)

    X_test = sparse.load_npz(
        TEST_MATRIX_PATH
    ).tocsr()

    test_ids = np.load(
        TEST_IDS_PATH,
        allow_pickle=False,
    )

    if X_test.shape[0] == 0:
        raise ValueError(
            "Test matrix contains no rows."
        )

    if X_test.shape[1] == 0:
        raise ValueError(
            "Test matrix contains no features."
        )

    if X_test.shape[0] != len(test_ids):
        raise ValueError(
            "Test rows and ID rows do not match."
        )

    if np.isnan(X_test.data).any():
        raise ValueError(
            "Test matrix contains NaN values."
        )

    if np.isinf(X_test.data).any():
        raise ValueError(
            "Test matrix contains infinity."
        )

    if len(np.unique(test_ids)) != len(test_ids):
        raise ValueError(
            "Test IDs contain duplicates."
        )

    return X_test, test_ids


# =============================================================================
# Prediction
# =============================================================================

def generate_predictions(
    model: Any,
    X_test: sparse.csr_matrix,
    use_log_target: bool,
) -> np.ndarray:
    raw_predictions = np.asarray(
        model.predict(X_test),
        dtype=np.float64,
    ).reshape(-1)

    if use_log_target:
        predictions = np.expm1(raw_predictions)
    else:
        predictions = raw_predictions

    predictions = np.maximum(
        predictions,
        MINIMUM_ALLOWED_PREDICTION,
    )

    if np.isnan(predictions).any():
        raise ValueError(
            "Generated predictions contain NaN."
        )

    if np.isinf(predictions).any():
        raise ValueError(
            "Generated predictions contain infinity."
        )

    return predictions


# =============================================================================
# Validation and saving
# =============================================================================

def build_validation_report(
    X_test: sparse.csr_matrix,
    test_ids: np.ndarray,
    predictions: np.ndarray,
    expected_feature_count: int,
) -> pd.DataFrame:
    checks = [
        {
            "check": "test_rows_match_ids",
            "passed": X_test.shape[0] == len(test_ids),
            "observed": X_test.shape[0],
            "expected": len(test_ids),
        },
        {
            "check": "test_features_match_model",
            "passed": X_test.shape[1]
            == expected_feature_count,
            "observed": X_test.shape[1],
            "expected": expected_feature_count,
        },
        {
            "check": "prediction_rows_match_test",
            "passed": len(predictions)
            == X_test.shape[0],
            "observed": len(predictions),
            "expected": X_test.shape[0],
        },
        {
            "check": "predictions_are_finite",
            "passed": bool(
                np.isfinite(predictions).all()
            ),
            "observed": int(
                np.isfinite(predictions).sum()
            ),
            "expected": len(predictions),
        },
        {
            "check": "predictions_are_non_negative",
            "passed": bool(
                (predictions >= 0).all()
            ),
            "observed": int(
                (predictions >= 0).sum()
            ),
            "expected": len(predictions),
        },
        {
            "check": "test_ids_are_unique",
            "passed": len(np.unique(test_ids))
            == len(test_ids),
            "observed": len(np.unique(test_ids)),
            "expected": len(test_ids),
        },
    ]

    validation_df = pd.DataFrame(checks)

    if not validation_df["passed"].all():
        failed_checks = validation_df.loc[
            ~validation_df["passed"],
            "check",
        ].tolist()

        raise ValueError(
            f"Prediction validation failed: "
            f"{failed_checks}"
        )

    return validation_df


def save_predictions(
    test_ids: np.ndarray,
    predictions: np.ndarray,
) -> pd.DataFrame:
    predictions_df = pd.DataFrame(
        {
            ID_COLUMN: test_ids,
            TARGET_COLUMN: predictions,
        }
    )

    predictions_df.to_csv(
        PREDICTIONS_PATH,
        index=False,
        float_format="%.6f",
    )

    np.save(
        PREDICTIONS_NUMPY_PATH,
        predictions,
        allow_pickle=False,
    )

    return predictions_df


def save_summary(
    X_test: sparse.csr_matrix,
    predictions: np.ndarray,
    manifest: dict[str, Any],
    use_log_target: bool,
    execution_seconds: float,
) -> None:
    summary = {
        "step": 17,
        "pipeline": "Production Prediction Pipeline",
        "model_name": manifest.get(
            "model_name"
        ),
        "package_version": manifest.get(
            "package_version"
        ),
        "target_transformation": (
            "log1p"
            if use_log_target
            else "none"
        ),
        "test_data": {
            "rows": int(X_test.shape[0]),
            "features": int(X_test.shape[1]),
            "non_zero_values": int(
                X_test.nnz
            ),
            "density": float(
                X_test.nnz
                / (
                    X_test.shape[0]
                    * X_test.shape[1]
                )
            ),
        },
        "prediction_statistics": {
            "count": int(len(predictions)),
            "minimum": float(
                predictions.min()
            ),
            "maximum": float(
                predictions.max()
            ),
            "mean": float(
                predictions.mean()
            ),
            "median": float(
                np.median(predictions)
            ),
            "standard_deviation": float(
                predictions.std(ddof=0)
            ),
            "percentile_01": float(
                np.percentile(predictions, 1)
            ),
            "percentile_25": float(
                np.percentile(predictions, 25)
            ),
            "percentile_75": float(
                np.percentile(predictions, 75)
            ),
            "percentile_99": float(
                np.percentile(predictions, 99)
            ),
        },
        "artifacts": {
            "csv_predictions": str(
                PREDICTIONS_PATH
            ),
            "numpy_predictions": str(
                PREDICTIONS_NUMPY_PATH
            ),
            "validation_report": str(
                VALIDATION_PATH
            ),
        },
        "execution_seconds": execution_seconds,
    }

    with SUMMARY_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            sanitize_json(summary),
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    started = time.perf_counter()

    prepare_directories()
    logger = setup_logging()

    logger.info("=" * 80)
    logger.info(
        "HOUSE PRICES - PRODUCTION PREDICTION PIPELINE"
    )
    logger.info("=" * 80)

    (
        model,
        use_log_target,
        feature_names,
        manifest,
    ) = load_model_artifact()

    X_test, test_ids = load_test_data()

    logger.info(
        "Loaded model: %s",
        manifest.get("model_name"),
    )
    logger.info(
        "Test matrix shape: %s",
        X_test.shape,
    )
    logger.info(
        "Expected feature count: %s",
        len(feature_names),
    )
    logger.info(
        "Target inverse transformation: %s",
        "expm1"
        if use_log_target
        else "none",
    )

    if X_test.shape[1] != len(
        feature_names
    ):
        raise ValueError(
            "Test matrix feature count does not match "
            "the packaged model schema."
        )

    predictions = generate_predictions(
        model,
        X_test,
        use_log_target,
    )

    validation_df = build_validation_report(
        X_test,
        test_ids,
        predictions,
        len(feature_names),
    )

    predictions_df = save_predictions(
        test_ids,
        predictions,
    )

    validation_df.to_csv(
        VALIDATION_PATH,
        index=False,
    )

    execution_seconds = (
        time.perf_counter() - started
    )

    save_summary(
        X_test,
        predictions,
        manifest,
        use_log_target,
        execution_seconds,
    )

    logger.info(
        "Predictions generated: %s",
        len(predictions_df),
    )
    logger.info(
        "Minimum prediction: %.2f",
        predictions.min(),
    )
    logger.info(
        "Maximum prediction: %.2f",
        predictions.max(),
    )
    logger.info(
        "Mean prediction: %.2f",
        predictions.mean(),
    )
    logger.info(
        "Predictions saved to: %s",
        PREDICTIONS_PATH,
    )
    logger.info(
        "Validation report saved to: %s",
        VALIDATION_PATH,
    )
    logger.info(
        "Execution time: %.2f seconds",
        execution_seconds,
    )
    logger.info("Validation: PASSED")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()