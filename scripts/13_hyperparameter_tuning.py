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
    make_scorer,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
)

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

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "hyperparameter_tuning"
ARTIFACTS_DIR = OUTPUT_ROOT / "artifacts"
REPORTS_DIR = OUTPUT_ROOT / "reports"
PREDICTIONS_DIR = OUTPUT_ROOT / "predictions"
LOGS_DIR = PROJECT_ROOT / "logs"

BEST_MODEL_PATH = ARTIFACTS_DIR / "best_xgboost_model.pkl"
BEST_MODEL_JSON_PATH = ARTIFACTS_DIR / "best_xgboost_model.json"
BEST_PARAMS_PATH = ARTIFACTS_DIR / "best_parameters.json"

SEARCH_RESULTS_PATH = REPORTS_DIR / "01_search_results.csv"
SUMMARY_PATH = REPORTS_DIR / "02_tuning_summary.json"
TRAIN_PREDICTIONS_PATH = (
    PREDICTIONS_DIR / "full_train_predictions.csv"
)
LOG_PATH = LOGS_DIR / "13_hyperparameter_tuning.log"

RANDOM_STATE = 42
N_SPLITS = 5
N_ITERATIONS = 30
N_JOBS = -1
USE_LOG_TARGET = True

BASE_MODEL_PARAMS = {
    "objective": "reg:squarederror",
    "random_state": RANDOM_STATE,
    "n_jobs": 1,
    "tree_method": "hist",
    "eval_metric": "rmse",
}

PARAMETER_DISTRIBUTIONS = {
    "n_estimators": [
        500,
        800,
        1200,
        1600,
        2200,
    ],
    "learning_rate": [
        0.01,
        0.02,
        0.03,
        0.05,
        0.08,
    ],
    "max_depth": [
        2,
        3,
        4,
        5,
        6,
    ],
    "min_child_weight": [
        1,
        2,
        3,
        5,
        8,
    ],
    "subsample": [
        0.70,
        0.80,
        0.90,
        1.00,
    ],
    "colsample_bytree": [
        0.70,
        0.80,
        0.90,
        1.00,
    ],
    "gamma": [
        0.0,
        0.01,
        0.05,
        0.10,
        0.20,
    ],
    "reg_alpha": [
        0.0,
        0.0001,
        0.001,
        0.01,
        0.10,
    ],
    "reg_lambda": [
        0.50,
        1.00,
        2.00,
        5.00,
        10.00,
    ],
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
    logger = logging.getLogger("hyperparameter_tuning")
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


def rmsle_metric(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    y_true = np.maximum(y_true, 0)
    y_pred = np.maximum(y_pred, 0)

    return float(
        np.sqrt(
            mean_squared_error(
                np.log1p(y_true),
                np.log1p(y_pred),
            )
        )
    )


def negative_rmsle_scorer(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    if USE_LOG_TARGET:
        y_true = np.expm1(y_true)
        y_pred = np.expm1(y_pred)

    return -rmsle_metric(y_true, y_pred)


RMSLE_SCORER = make_scorer(
    negative_rmsle_scorer,
    greater_is_better=True,
)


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
        "rmsle": rmsle_metric(y_true, y_pred),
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

    if np.isnan(y).any() or np.isinf(y).any():
        raise ValueError(
            "Target contains NaN or infinity."
        )

    if (y <= 0).any():
        raise ValueError(
            "SalePrice target must contain positive values."
        )

    return X, y, train_ids, feature_names


# =============================================================================
# Tuning
# =============================================================================

def create_search() -> RandomizedSearchCV:
    model = XGBRegressor(**BASE_MODEL_PARAMS)

    cv = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    return RandomizedSearchCV(
        estimator=model,
        param_distributions=PARAMETER_DISTRIBUTIONS,
        n_iter=N_ITERATIONS,
        scoring=RMSLE_SCORER,
        n_jobs=N_JOBS,
        cv=cv,
        random_state=RANDOM_STATE,
        verbose=2,
        return_train_score=True,
        refit=True,
        error_score="raise",
    )


def fit_search(
    search: RandomizedSearchCV,
    X: sparse.csr_matrix,
    y: np.ndarray,
) -> RandomizedSearchCV:
    y_fit = (
        np.log1p(y)
        if USE_LOG_TARGET
        else y
    )

    search.fit(X, y_fit)
    return search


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

def save_search_results(
    search: RandomizedSearchCV,
) -> pd.DataFrame:
    results_df = pd.DataFrame(search.cv_results_)

    results_df["mean_test_rmsle"] = (
        -results_df["mean_test_score"]
    )
    results_df["std_test_rmsle"] = (
        results_df["std_test_score"]
    )

    results_df["mean_train_rmsle"] = (
        -results_df["mean_train_score"]
    )
    results_df["std_train_rmsle"] = (
        results_df["std_train_score"]
    )

    selected_columns = [
        "rank_test_score",
        "mean_test_rmsle",
        "std_test_rmsle",
        "mean_train_rmsle",
        "std_train_rmsle",
        "mean_fit_time",
        "std_fit_time",
        "mean_score_time",
        "params",
    ]

    results_df = results_df[
        selected_columns
    ].sort_values(
        "rank_test_score",
        ascending=True,
    )

    results_df.to_csv(
        SEARCH_RESULTS_PATH,
        index=False,
    )

    return results_df


def save_model(
    model: XGBRegressor,
    feature_names: list[str],
    best_params: dict[str, Any],
) -> None:
    artifact = {
        "model": model,
        "use_log_target": USE_LOG_TARGET,
        "feature_names": feature_names,
        "best_parameters": best_params,
        "base_parameters": BASE_MODEL_PARAMS,
    }

    with BEST_MODEL_PATH.open("wb") as file:
        pickle.dump(artifact, file)

    model.save_model(BEST_MODEL_JSON_PATH)

    with BEST_PARAMS_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            sanitize_json(best_params),
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )


def save_predictions(
    train_ids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    predictions_df = pd.DataFrame(
        {
            "Id": train_ids,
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
        TRAIN_PREDICTIONS_PATH,
        index=False,
    )


def save_summary(
    X: sparse.csr_matrix,
    y: np.ndarray,
    search: RandomizedSearchCV,
    train_metrics: dict[str, float],
    execution_seconds: float,
) -> None:
    summary = {
        "step": 13,
        "pipeline": "XGBoost Randomized Hyperparameter Tuning",
        "use_log_target": USE_LOG_TARGET,
        "random_state": RANDOM_STATE,
        "cv_folds": N_SPLITS,
        "search_iterations": N_ITERATIONS,
        "scoring": "negative_rmsle",
        "data": {
            "shape": list(X.shape),
            "rows": int(X.shape[0]),
            "features": int(X.shape[1]),
        },
        "best_result": {
            "best_cv_rmsle": float(
                -search.best_score_
            ),
            "best_parameters": search.best_params_,
            "best_index": int(search.best_index_),
        },
        "full_train_metrics": train_metrics,
        "artifacts": {
            "best_model_pickle": str(
                BEST_MODEL_PATH
            ),
            "best_model_json": str(
                BEST_MODEL_JSON_PATH
            ),
            "best_parameters": str(
                BEST_PARAMS_PATH
            ),
            "search_results": str(
                SEARCH_RESULTS_PATH
            ),
            "train_predictions": str(
                TRAIN_PREDICTIONS_PATH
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
        "HOUSE PRICES - XGBOOST HYPERPARAMETER TUNING"
    )
    logger.info("=" * 80)

    X, y, train_ids, feature_names = load_inputs()

    logger.info("Training shape: %s", X.shape)
    logger.info("CV folds: %s", N_SPLITS)
    logger.info("Random search iterations: %s", N_ITERATIONS)
    logger.info(
        "Target transformation: %s",
        "log1p" if USE_LOG_TARGET else "none",
    )
    logger.info(
        "Total parameter combinations sampled: %s",
        N_ITERATIONS,
    )

    search = create_search()
    search = fit_search(search, X, y)

    best_model = search.best_estimator_
    predictions = predict_original_scale(
        best_model,
        X,
    )

    train_metrics = calculate_metrics(
        y,
        predictions,
    )

    save_search_results(search)

    save_model(
        best_model,
        feature_names,
        search.best_params_,
    )

    save_predictions(
        train_ids,
        y,
        predictions,
    )

    execution_seconds = time.perf_counter() - started

    save_summary(
        X,
        y,
        search,
        train_metrics,
        execution_seconds,
    )

    logger.info("-" * 80)
    logger.info(
        "Best CV RMSLE: %.6f",
        -search.best_score_,
    )
    logger.info(
        "Best parameters: %s",
        search.best_params_,
    )
    logger.info(
        "Full-train RMSE: %.4f",
        train_metrics["rmse"],
    )
    logger.info(
        "Full-train MAE: %.4f",
        train_metrics["mae"],
    )
    logger.info(
        "Full-train R2: %.4f",
        train_metrics["r2"],
    )
    logger.info(
        "Full-train RMSLE: %.6f",
        train_metrics["rmsle"],
    )
    logger.info(
        "Best model saved to: %s",
        BEST_MODEL_PATH,
    )
    logger.info(
        "Search results saved to: %s",
        SEARCH_RESULTS_PATH,
    )
    logger.info(
        "Execution time: %.2f seconds",
        execution_seconds,
    )
    logger.info("Validation: PASSED")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()