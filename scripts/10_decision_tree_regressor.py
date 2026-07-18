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
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor


# =============================================================================
# Configuration
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ENCODING_ROOT = PROJECT_ROOT / "outputs" / "encoding"
ENCODED_DIR = ENCODING_ROOT / "processed"
ENCODING_ARTIFACTS_DIR = ENCODING_ROOT / "artifacts"

TRAIN_MATRIX_PATH = ENCODED_DIR / "X_train_encoded.npz"
TARGET_PATH = ENCODED_DIR / "y_train.npy"
TRAIN_IDS_PATH = ENCODED_DIR / "train_ids.npy"
FEATURE_NAMES_PATH = (
    ENCODING_ARTIFACTS_DIR / "encoded_feature_names.json"
)

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "decision_tree"
ARTIFACTS_DIR = OUTPUT_ROOT / "artifacts"
REPORTS_DIR = OUTPUT_ROOT / "reports"
PREDICTIONS_DIR = OUTPUT_ROOT / "predictions"
LOGS_DIR = PROJECT_ROOT / "logs"

MODEL_PATH = ARTIFACTS_DIR / "decision_tree_regressor.pkl"
METRICS_PATH = REPORTS_DIR / "01_metrics.json"
FEATURE_IMPORTANCE_PATH = REPORTS_DIR / "02_feature_importance.csv"
VALIDATION_PREDICTIONS_PATH = (
    PREDICTIONS_DIR / "validation_predictions.csv"
)
MODEL_CONFIG_PATH = ARTIFACTS_DIR / "model_config.json"
LOG_PATH = LOGS_DIR / "10_decision_tree.log"

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20

USE_LOG_TARGET = True

MODEL_PARAMS = {
    "criterion": "squared_error",
    "splitter": "best",
    "max_depth": 12,
    "min_samples_split": 10,
    "min_samples_leaf": 5,
    "max_features": None,
    "random_state": RANDOM_STATE,
}


# =============================================================================
# Setup
# =============================================================================

def prepare_directories() -> None:
    for directory in (
        ARTIFACTS_DIR,
        REPORTS_DIR,
        PREDICTIONS_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("decision_tree_training")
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
        raise ValueError(f"Expected a file but found: {path}")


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


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    rmse = float(
        np.sqrt(mean_squared_error(y_true, y_pred))
    )
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    log_rmse = float(
        np.sqrt(
            mean_squared_error(
                np.log1p(np.maximum(y_true, 0)),
                np.log1p(np.maximum(y_pred, 0)),
            )
        )
    )

    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "rmsle": log_rmse,
    }


# =============================================================================
# Loading and validation
# =============================================================================

def load_inputs() -> tuple[
    sparse.csr_matrix,
    np.ndarray,
    np.ndarray,
    list[str],
]:
    for path in (
        TRAIN_MATRIX_PATH,
        TARGET_PATH,
        TRAIN_IDS_PATH,
        FEATURE_NAMES_PATH,
    ):
        validate_file(path)

    X = sparse.load_npz(TRAIN_MATRIX_PATH).tocsr()
    y = np.load(TARGET_PATH, allow_pickle=False)
    train_ids = np.load(
        TRAIN_IDS_PATH,
        allow_pickle=False,
    )
    feature_names = load_json(FEATURE_NAMES_PATH)

    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("Training matrix is empty.")

    if X.shape[0] != len(y):
        raise ValueError(
            "Training rows and target rows do not match."
        )

    if X.shape[0] != len(train_ids):
        raise ValueError(
            "Training rows and ID rows do not match."
        )

    if X.shape[1] != len(feature_names):
        raise ValueError(
            "Feature-name count does not match matrix columns."
        )

    if np.isnan(X.data).any():
        raise ValueError("Training matrix contains NaN.")

    if np.isinf(X.data).any():
        raise ValueError(
            "Training matrix contains infinity."
        )

    if np.isnan(y).any():
        raise ValueError("Target contains NaN.")

    if np.isinf(y).any():
        raise ValueError("Target contains infinity.")

    if (y <= 0).any():
        raise ValueError(
            "SalePrice target must contain positive values."
        )

    return X, y, train_ids, feature_names


# =============================================================================
# Training
# =============================================================================

def train_model(
    X_train: sparse.csr_matrix,
    y_train: np.ndarray,
) -> DecisionTreeRegressor:
    target_for_training = (
        np.log1p(y_train)
        if USE_LOG_TARGET
        else y_train
    )

    model = DecisionTreeRegressor(**MODEL_PARAMS)
    model.fit(X_train, target_for_training)

    return model


def predict_original_scale(
    model: DecisionTreeRegressor,
    X: sparse.csr_matrix,
) -> np.ndarray:
    predictions = model.predict(X)

    if USE_LOG_TARGET:
        predictions = np.expm1(predictions)

    return np.maximum(predictions, 0.0)


# =============================================================================
# Saving
# =============================================================================

def save_model(
    model: DecisionTreeRegressor,
    feature_names: list[str],
) -> None:
    artifact = {
        "model": model,
        "use_log_target": USE_LOG_TARGET,
        "feature_names": feature_names,
        "model_params": MODEL_PARAMS,
    }

    with MODEL_PATH.open("wb") as file:
        pickle.dump(artifact, file)


def save_feature_importance(
    model: DecisionTreeRegressor,
    feature_names: list[str],
) -> None:
    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": model.feature_importances_,
        }
    )

    importance_df = importance_df.sort_values(
        "importance",
        ascending=False,
    ).reset_index(drop=True)

    importance_df["rank"] = (
        np.arange(len(importance_df)) + 1
    )

    importance_df = importance_df[
        ["rank", "feature", "importance"]
    ]

    importance_df.to_csv(
        FEATURE_IMPORTANCE_PATH,
        index=False,
    )


def save_validation_predictions(
    validation_ids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    predictions_df = pd.DataFrame(
        {
            "Id": validation_ids,
            "ActualSalePrice": y_true,
            "PredictedSalePrice": y_pred,
            "AbsoluteError": np.abs(y_true - y_pred),
            "PercentageError": (
                np.abs(y_true - y_pred)
                / np.maximum(y_true, 1)
                * 100
            ),
        }
    )

    predictions_df.to_csv(
        VALIDATION_PREDICTIONS_PATH,
        index=False,
    )


def save_reports(
    X: sparse.csr_matrix,
    X_train: sparse.csr_matrix,
    X_validation: sparse.csr_matrix,
    train_metrics: dict[str, float],
    validation_metrics: dict[str, float],
    model: DecisionTreeRegressor,
    execution_seconds: float,
) -> None:
    report = {
        "step": 10,
        "model": "DecisionTreeRegressor",
        "use_log_target": USE_LOG_TARGET,
        "random_state": RANDOM_STATE,
        "validation_size": VALIDATION_SIZE,
        "model_parameters": MODEL_PARAMS,
        "data": {
            "full_shape": list(X.shape),
            "train_shape": list(X_train.shape),
            "validation_shape": list(
                X_validation.shape
            ),
        },
        "tree": {
            "depth": int(model.get_depth()),
            "leaf_count": int(model.get_n_leaves()),
        },
        "metrics": {
            "train": train_metrics,
            "validation": validation_metrics,
        },
        "generalization_gap": {
            "rmse": (
                validation_metrics["rmse"]
                - train_metrics["rmse"]
            ),
            "rmsle": (
                validation_metrics["rmsle"]
                - train_metrics["rmsle"]
            ),
            "r2": (
                train_metrics["r2"]
                - validation_metrics["r2"]
            ),
        },
        "artifacts": {
            "model": str(MODEL_PATH),
            "feature_importance": str(
                FEATURE_IMPORTANCE_PATH
            ),
            "validation_predictions": str(
                VALIDATION_PREDICTIONS_PATH
            ),
        },
        "execution_seconds": execution_seconds,
    }

    with METRICS_PATH.open(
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

    config = {
        "model_class": "DecisionTreeRegressor",
        "model_parameters": MODEL_PARAMS,
        "use_log_target": USE_LOG_TARGET,
        "input_matrix": str(TRAIN_MATRIX_PATH),
        "target_path": str(TARGET_PATH),
        "feature_names_path": str(
            FEATURE_NAMES_PATH
        ),
    }

    with MODEL_CONFIG_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            sanitize_json(config),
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
        "HOUSE PRICES - DECISION TREE REGRESSION PIPELINE"
    )
    logger.info("=" * 80)

    X, y, train_ids, feature_names = load_inputs()

    logger.info("Full training shape: %s", X.shape)
    logger.info(
        "Target transformation: %s",
        "log1p" if USE_LOG_TARGET else "none",
    )
    logger.info("Model parameters: %s", MODEL_PARAMS)

    (
        X_train,
        X_validation,
        y_train,
        y_validation,
        ids_train,
        ids_validation,
    ) = train_test_split(
        X,
        y,
        train_ids,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
    )

    logger.info("Train shape: %s", X_train.shape)
    logger.info(
        "Validation shape: %s",
        X_validation.shape,
    )

    model = train_model(X_train, y_train)

    train_predictions = predict_original_scale(
        model,
        X_train,
    )
    validation_predictions = predict_original_scale(
        model,
        X_validation,
    )

    train_metrics = calculate_metrics(
        y_train,
        train_predictions,
    )
    validation_metrics = calculate_metrics(
        y_validation,
        validation_predictions,
    )

    save_model(model, feature_names)
    save_feature_importance(model, feature_names)

    save_validation_predictions(
        ids_validation,
        y_validation,
        validation_predictions,
    )

    execution_seconds = time.perf_counter() - started

    save_reports(
        X,
        X_train,
        X_validation,
        train_metrics,
        validation_metrics,
        model,
        execution_seconds,
    )

    logger.info(
        "Tree depth: %s",
        model.get_depth(),
    )
    logger.info(
        "Tree leaves: %s",
        model.get_n_leaves(),
    )

    logger.info(
        "Train RMSE: %.4f | MAE: %.4f | R2: %.4f | RMSLE: %.6f",
        train_metrics["rmse"],
        train_metrics["mae"],
        train_metrics["r2"],
        train_metrics["rmsle"],
    )

    logger.info(
        "Validation RMSE: %.4f | MAE: %.4f | R2: %.4f | RMSLE: %.6f",
        validation_metrics["rmse"],
        validation_metrics["mae"],
        validation_metrics["r2"],
        validation_metrics["rmsle"],
    )

    logger.info("Model saved to: %s", MODEL_PATH)
    logger.info(
        "Feature importance saved to: %s",
        FEATURE_IMPORTANCE_PATH,
    )
    logger.info(
        "Validation predictions saved to: %s",
        VALIDATION_PREDICTIONS_PATH,
    )
    logger.info(
        "Execution time: %.2f seconds",
        execution_seconds,
    )
    logger.info("Validation: PASSED")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()