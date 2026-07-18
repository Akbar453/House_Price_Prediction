from __future__ import annotations

import json
import logging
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
from sklearn.model_selection import KFold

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

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "cross_validation"
REPORTS_DIR = OUTPUT_ROOT / "reports"
PREDICTIONS_DIR = OUTPUT_ROOT / "predictions"
LOGS_DIR = PROJECT_ROOT / "logs"

FOLD_METRICS_PATH = REPORTS_DIR / "01_fold_metrics.csv"
SUMMARY_METRICS_PATH = REPORTS_DIR / "02_cv_summary.json"
OOF_PREDICTIONS_PATH = (
    PREDICTIONS_DIR / "oof_predictions.csv"
)
LOG_PATH = LOGS_DIR / "12_cross_validation.log"

N_SPLITS = 5
RANDOM_STATE = 42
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
        REPORTS_DIR,
        PREDICTIONS_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("cross_validation")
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
    return {
        "rmse": float(
            np.sqrt(mean_squared_error(y_true, y_pred))
        ),
        "mae": float(
            mean_absolute_error(y_true, y_pred)
        ),
        "r2": float(
            r2_score(y_true, y_pred)
        ),
        "rmsle": float(
            np.sqrt(
                mean_squared_error(
                    np.log1p(np.maximum(y_true, 0)),
                    np.log1p(np.maximum(y_pred, 0)),
                )
            )
        ),
    }


# =============================================================================
# Input loading
# =============================================================================

def load_inputs() -> tuple[
    sparse.csr_matrix,
    np.ndarray,
    np.ndarray,
]:
    for path in (
        TRAIN_MATRIX_PATH,
        TARGET_PATH,
        TRAIN_IDS_PATH,
    ):
        validate_file(path)

    X = sparse.load_npz(TRAIN_MATRIX_PATH).tocsr()
    y = np.load(TARGET_PATH, allow_pickle=False)
    train_ids = np.load(
        TRAIN_IDS_PATH,
        allow_pickle=False,
    )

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

    if np.isnan(X.data).any():
        raise ValueError("Training matrix contains NaN.")

    if np.isinf(X.data).any():
        raise ValueError(
            "Training matrix contains infinity."
        )

    if np.isnan(y).any() or np.isinf(y).any():
        raise ValueError(
            "Target contains NaN or infinity."
        )

    if (y <= 0).any():
        raise ValueError(
            "SalePrice target must contain positive values."
        )

    return X, y, train_ids


# =============================================================================
# Model
# =============================================================================

def create_model() -> XGBRegressor:
    return XGBRegressor(**MODEL_PARAMS)


def fit_model(
    model: XGBRegressor,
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

    try:
        model.fit(
            X_train,
            y_train_fit,
            eval_set=[
                (X_validation, y_validation_fit),
            ],
            verbose=False,
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        )
    except TypeError:
        model.set_params(
            early_stopping_rounds=EARLY_STOPPING_ROUNDS
        )
        model.fit(
            X_train,
            y_train_fit,
            eval_set=[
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
# Cross-validation
# =============================================================================

def run_cross_validation(
    X: sparse.csr_matrix,
    y: np.ndarray,
    train_ids: np.ndarray,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    kfold = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    oof_predictions = np.zeros(len(y), dtype=np.float64)
    fold_rows: list[dict[str, Any]] = []

    for fold_number, (
        train_index,
        validation_index,
    ) in enumerate(kfold.split(X), start=1):
        fold_started = time.perf_counter()

        X_train = X[train_index]
        X_validation = X[validation_index]

        y_train = y[train_index]
        y_validation = y[validation_index]

        model = create_model()
        model = fit_model(
            model,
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

        oof_predictions[
            validation_index
        ] = validation_predictions

        train_metrics = calculate_metrics(
            y_train,
            train_predictions,
        )
        validation_metrics = calculate_metrics(
            y_validation,
            validation_predictions,
        )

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

        fold_seconds = (
            time.perf_counter() - fold_started
        )

        fold_rows.append(
            {
                "fold": fold_number,
                "train_rows": len(train_index),
                "validation_rows": len(
                    validation_index
                ),
                "best_iteration": (
                    int(best_iteration)
                    if best_iteration is not None
                    else None
                ),
                "best_score": best_score,
                "train_rmse": train_metrics["rmse"],
                "train_mae": train_metrics["mae"],
                "train_r2": train_metrics["r2"],
                "train_rmsle": train_metrics["rmsle"],
                "validation_rmse": (
                    validation_metrics["rmse"]
                ),
                "validation_mae": (
                    validation_metrics["mae"]
                ),
                "validation_r2": (
                    validation_metrics["r2"]
                ),
                "validation_rmsle": (
                    validation_metrics["rmsle"]
                ),
                "fold_seconds": fold_seconds,
            }
        )

        logger.info(
            "Fold %s/%s | RMSE: %.4f | MAE: %.4f | "
            "R2: %.4f | RMSLE: %.6f | Best iteration: %s",
            fold_number,
            N_SPLITS,
            validation_metrics["rmse"],
            validation_metrics["mae"],
            validation_metrics["r2"],
            validation_metrics["rmsle"],
            best_iteration,
        )

    fold_metrics_df = pd.DataFrame(fold_rows)

    oof_df = pd.DataFrame(
        {
            "Id": train_ids,
            "ActualSalePrice": y,
            "OOFPredictedSalePrice": oof_predictions,
            "AbsoluteError": np.abs(
                y - oof_predictions
            ),
            "PercentageError": (
                np.abs(y - oof_predictions)
                / np.maximum(y, 1)
                * 100
            ),
        }
    )

    return fold_metrics_df, oof_df


# =============================================================================
# Saving reports
# =============================================================================

def save_reports(
    X: sparse.csr_matrix,
    y: np.ndarray,
    fold_metrics_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    execution_seconds: float,
) -> dict[str, float]:
    fold_metrics_df.to_csv(
        FOLD_METRICS_PATH,
        index=False,
    )

    oof_df.to_csv(
        OOF_PREDICTIONS_PATH,
        index=False,
    )

    overall_metrics = calculate_metrics(
        y,
        oof_df["OOFPredictedSalePrice"].to_numpy(),
    )

    summary = {
        "step": 12,
        "pipeline": "XGBoost K-Fold Cross Validation",
        "n_splits": N_SPLITS,
        "shuffle": True,
        "random_state": RANDOM_STATE,
        "use_log_target": USE_LOG_TARGET,
        "early_stopping_rounds": (
            EARLY_STOPPING_ROUNDS
        ),
        "model_parameters": MODEL_PARAMS,
        "data": {
            "shape": list(X.shape),
            "rows": int(X.shape[0]),
            "features": int(X.shape[1]),
        },
        "fold_statistics": {
            "validation_rmse_mean": float(
                fold_metrics_df[
                    "validation_rmse"
                ].mean()
            ),
            "validation_rmse_std": float(
                fold_metrics_df[
                    "validation_rmse"
                ].std(ddof=1)
            ),
            "validation_mae_mean": float(
                fold_metrics_df[
                    "validation_mae"
                ].mean()
            ),
            "validation_mae_std": float(
                fold_metrics_df[
                    "validation_mae"
                ].std(ddof=1)
            ),
            "validation_r2_mean": float(
                fold_metrics_df[
                    "validation_r2"
                ].mean()
            ),
            "validation_r2_std": float(
                fold_metrics_df[
                    "validation_r2"
                ].std(ddof=1)
            ),
            "validation_rmsle_mean": float(
                fold_metrics_df[
                    "validation_rmsle"
                ].mean()
            ),
            "validation_rmsle_std": float(
                fold_metrics_df[
                    "validation_rmsle"
                ].std(ddof=1)
            ),
        },
        "overall_oof_metrics": overall_metrics,
        "artifacts": {
            "fold_metrics": str(
                FOLD_METRICS_PATH
            ),
            "oof_predictions": str(
                OOF_PREDICTIONS_PATH
            ),
        },
        "execution_seconds": execution_seconds,
    }

    with SUMMARY_METRICS_PATH.open(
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

    return overall_metrics


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    started = time.perf_counter()

    prepare_directories()
    logger = setup_logging()

    logger.info("=" * 80)
    logger.info(
        "HOUSE PRICES - XGBOOST CROSS-VALIDATION PIPELINE"
    )
    logger.info("=" * 80)

    X, y, train_ids = load_inputs()

    logger.info("Training shape: %s", X.shape)
    logger.info("Number of folds: %s", N_SPLITS)
    logger.info(
        "Target transformation: %s",
        "log1p" if USE_LOG_TARGET else "none",
    )

    fold_metrics_df, oof_df = run_cross_validation(
        X,
        y,
        train_ids,
        logger,
    )

    execution_seconds = time.perf_counter() - started

    overall_metrics = save_reports(
        X,
        y,
        fold_metrics_df,
        oof_df,
        execution_seconds,
    )

    logger.info("-" * 80)
    logger.info(
        "Mean Validation RMSE: %.4f ± %.4f",
        fold_metrics_df[
            "validation_rmse"
        ].mean(),
        fold_metrics_df[
            "validation_rmse"
        ].std(ddof=1),
    )
    logger.info(
        "Mean Validation RMSLE: %.6f ± %.6f",
        fold_metrics_df[
            "validation_rmsle"
        ].mean(),
        fold_metrics_df[
            "validation_rmsle"
        ].std(ddof=1),
    )
    logger.info(
        "Overall OOF RMSE: %.4f",
        overall_metrics["rmse"],
    )
    logger.info(
        "Overall OOF MAE: %.4f",
        overall_metrics["mae"],
    )
    logger.info(
        "Overall OOF R2: %.4f",
        overall_metrics["r2"],
    )
    logger.info(
        "Overall OOF RMSLE: %.6f",
        overall_metrics["rmsle"],
    )
    logger.info(
        "Fold metrics saved to: %s",
        FOLD_METRICS_PATH,
    )
    logger.info(
        "OOF predictions saved to: %s",
        OOF_PREDICTIONS_PATH,
    )
    logger.info(
        "Execution time: %.2f seconds",
        execution_seconds,
    )
    logger.info("Validation: PASSED")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()