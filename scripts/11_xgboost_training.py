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

try:
    from xgboost import XGBRegressor
except ImportError as exc:
    raise ImportError(
        "xgboost is not installed. Run: pip install xgboost"
    ) from exc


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

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "xgboost"
ARTIFACTS_DIR = OUTPUT_ROOT / "artifacts"
REPORTS_DIR = OUTPUT_ROOT / "reports"
PREDICTIONS_DIR = OUTPUT_ROOT / "predictions"
LOGS_DIR = PROJECT_ROOT / "logs"

MODEL_PICKLE_PATH = ARTIFACTS_DIR / "xgboost_regressor.pkl"
MODEL_JSON_PATH = ARTIFACTS_DIR / "xgboost_model.json"
MODEL_CONFIG_PATH = ARTIFACTS_DIR / "model_config.json"
METRICS_PATH = REPORTS_DIR / "01_metrics.json"
FEATURE_IMPORTANCE_PATH = REPORTS_DIR / "02_feature_importance.csv"
TRAINING_HISTORY_PATH = REPORTS_DIR / "03_training_history.csv"
VALIDATION_PREDICTIONS_PATH = (
    PREDICTIONS_DIR / "validation_predictions.csv"
)
LOG_PATH = LOGS_DIR / "11_xgboost_training.log"

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20
USE_LOG_TARGET = True
EARLY_STOPPING_ROUNDS = 100

MODEL_PARAMS = {
    "objective": "reg:squarederror",
    "n_estimators": 3000,
    "learning_rate": 0.02,
    "max_depth": 4,
    "min_child_weight": 1,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "reg_alpha": 0.001,
    "reg_lambda": 1.0,
    "gamma": 0.0,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "tree_method": "hist",
    "eval_metric": "rmse",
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
    logger = logging.getLogger("xgboost_training")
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
    rmsle = float(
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
        "rmsle": rmsle,
    }


# =============================================================================
# Loading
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
# Training and prediction
# =============================================================================

def train_model(
    X_train: sparse.csr_matrix,
    y_train: np.ndarray,
    X_validation: sparse.csr_matrix,
    y_validation: np.ndarray,
) -> XGBRegressor:
    y_train_fit = (
        np.log1p(y_train)
        if USE_LOG_TARGET
        else y_train
    )

    y_validation_fit = (
        np.log1p(y_validation)
        if USE_LOG_TARGET
        else y_validation
    )

    model = XGBRegressor(**MODEL_PARAMS)

    try:
        model.fit(
            X_train,
            y_train_fit,
            eval_set=[
                (X_train, y_train_fit),
                (X_validation, y_validation_fit),
            ],
            verbose=False,
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        )
    except TypeError:
        # Compatibility fallback for newer xgboost sklearn APIs.
        model.set_params(
            early_stopping_rounds=EARLY_STOPPING_ROUNDS
        )
        model.fit(
            X_train,
            y_train_fit,
            eval_set=[
                (X_train, y_train_fit),
                (X_validation, y_validation_fit),
            ],
            verbose=False,
        )

    return model


def predict_original_scale(
    model: XGBRegressor,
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
    model: XGBRegressor,
    feature_names: list[str],
) -> None:
    artifact = {
        "model": model,
        "use_log_target": USE_LOG_TARGET,
        "feature_names": feature_names,
        "model_params": MODEL_PARAMS,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
    }

    with MODEL_PICKLE_PATH.open("wb") as file:
        pickle.dump(artifact, file)

    model.save_model(MODEL_JSON_PATH)


def save_feature_importance(
    model: XGBRegressor,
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


def save_training_history(model: XGBRegressor) -> None:
    results = model.evals_result()

    rows: list[dict[str, Any]] = []
    datasets = list(results.keys())

    if not datasets:
        pd.DataFrame().to_csv(
            TRAINING_HISTORY_PATH,
            index=False,
        )
        return

    metric_names = list(results[datasets[0]].keys())
    if not metric_names:
        pd.DataFrame().to_csv(
            TRAINING_HISTORY_PATH,
            index=False,
        )
        return

    metric = metric_names[0]
    rounds = len(results[datasets[0]][metric])

    for iteration in range(rounds):
        row: dict[str, Any] = {
            "iteration": iteration + 1,
        }

        for dataset_name in datasets:
            row[
                f"{dataset_name}_{metric}"
            ] = results[dataset_name][metric][iteration]

        rows.append(row)

    pd.DataFrame(rows).to_csv(
        TRAINING_HISTORY_PATH,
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
    model: XGBRegressor,
    execution_seconds: float,
) -> None:
    best_iteration = getattr(
        model,
        "best_iteration",
        None,
    )
    best_score = getattr(
        model,
        "best_score",
        None,
    )

    report = {
        "step": 11,
        "model": "XGBRegressor",
        "use_log_target": USE_LOG_TARGET,
        "random_state": RANDOM_STATE,
        "validation_size": VALIDATION_SIZE,
        "early_stopping_rounds": (
            EARLY_STOPPING_ROUNDS
        ),
        "model_parameters": MODEL_PARAMS,
        "data": {
            "full_shape": list(X.shape),
            "train_shape": list(X_train.shape),
            "validation_shape": list(
                X_validation.shape
            ),
        },
        "training": {
            "best_iteration": best_iteration,
            "best_score": best_score,
            "actual_boosting_rounds": (
                int(best_iteration) + 1
                if best_iteration is not None
                else None
            ),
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
            "pickle_model": str(
                MODEL_PICKLE_PATH
            ),
            "native_model": str(MODEL_JSON_PATH),
            "feature_importance": str(
                FEATURE_IMPORTANCE_PATH
            ),
            "training_history": str(
                TRAINING_HISTORY_PATH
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
        "model_class": "XGBRegressor",
        "model_parameters": MODEL_PARAMS,
        "use_log_target": USE_LOG_TARGET,
        "early_stopping_rounds": (
            EARLY_STOPPING_ROUNDS
        ),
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
        "HOUSE PRICES - XGBOOST REGRESSION PIPELINE"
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

    model = train_model(
        X_train,
        y_train,
        X_validation,
        y_validation,
    )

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
    save_training_history(model)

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
        "Best iteration: %s",
        getattr(model, "best_iteration", None),
    )
    logger.info(
        "Best validation score: %s",
        getattr(model, "best_score", None),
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

    logger.info(
        "Pickle model saved to: %s",
        MODEL_PICKLE_PATH,
    )
    logger.info(
        "Native XGBoost model saved to: %s",
        MODEL_JSON_PATH,
    )
    logger.info(
        "Feature importance saved to: %s",
        FEATURE_IMPORTANCE_PATH,
    )
    logger.info(
        "Training history saved to: %s",
        TRAINING_HISTORY_PATH,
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