from __future__ import annotations

import json
import logging
import pickle
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# Configuration
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TUNING_ROOT = PROJECT_ROOT / "outputs" / "hyperparameter_tuning"
MODEL_PATH = TUNING_ROOT / "artifacts" / "best_xgboost_model.pkl"

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "feature_importance"
REPORTS_DIR = OUTPUT_ROOT / "reports"
PLOTS_DIR = OUTPUT_ROOT / "plots"
LOGS_DIR = PROJECT_ROOT / "logs"

ALL_IMPORTANCE_PATH = REPORTS_DIR / "01_all_feature_importance.csv"
TOP_FEATURES_PATH = REPORTS_DIR / "02_top_features.csv"
SUMMARY_PATH = REPORTS_DIR / "03_feature_importance_summary.json"

GAIN_PLOT_PATH = PLOTS_DIR / "01_top_features_gain.png"
WEIGHT_PLOT_PATH = PLOTS_DIR / "02_top_features_weight.png"
COVER_PLOT_PATH = PLOTS_DIR / "03_top_features_cover.png"
CUMULATIVE_PLOT_PATH = (
    PLOTS_DIR / "04_cumulative_gain_importance.png"
)

LOG_PATH = LOGS_DIR / "14_feature_importance.log"

TOP_N = 30
CUMULATIVE_THRESHOLDS = (0.80, 0.90, 0.95)


# =============================================================================
# Setup
# =============================================================================

def prepare_directories() -> None:
    for directory in (
        REPORTS_DIR,
        PLOTS_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("feature_importance")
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


def normalize_importance(
    values: np.ndarray,
) -> np.ndarray:
    total = values.sum()

    if total <= 0:
        return np.zeros_like(values, dtype=np.float64)

    return values / total


# =============================================================================
# Loading model
# =============================================================================

def load_model_artifact() -> tuple[Any, list[str], dict[str, Any]]:
    validate_file(MODEL_PATH)

    with MODEL_PATH.open("rb") as file:
        artifact = pickle.load(file)

    if not isinstance(artifact, dict):
        raise ValueError(
            "Invalid model artifact: expected dictionary."
        )

    required_keys = {
        "model",
        "feature_names",
        "best_parameters",
    }

    missing_keys = required_keys - set(artifact)

    if missing_keys:
        raise ValueError(
            f"Model artifact is missing keys: {sorted(missing_keys)}"
        )

    model = artifact["model"]
    feature_names = artifact["feature_names"]
    best_parameters = artifact["best_parameters"]

    if not hasattr(model, "get_booster"):
        raise TypeError(
            "Loaded model is not a compatible XGBoost model."
        )

    if not isinstance(feature_names, list):
        raise TypeError(
            "feature_names must be stored as a list."
        )

    return model, feature_names, best_parameters


# =============================================================================
# Importance extraction
# =============================================================================

def extract_importance(
    model: Any,
    feature_names: list[str],
) -> pd.DataFrame:
    booster = model.get_booster()

    importance_types = {
        "weight": booster.get_score(
            importance_type="weight"
        ),
        "gain": booster.get_score(
            importance_type="gain"
        ),
        "cover": booster.get_score(
            importance_type="cover"
        ),
        "total_gain": booster.get_score(
            importance_type="total_gain"
        ),
        "total_cover": booster.get_score(
            importance_type="total_cover"
        ),
    }

    rows: list[dict[str, Any]] = []

    for index, feature_name in enumerate(feature_names):
        fallback_key = f"f{index}"

        def get_value(
            values: dict[str, float],
        ) -> float:
            return float(
                values.get(
                    feature_name,
                    values.get(fallback_key, 0.0),
                )
            )

        rows.append(
            {
                "feature_index": index,
                "feature": feature_name,
                "weight": get_value(
                    importance_types["weight"]
                ),
                "gain": get_value(
                    importance_types["gain"]
                ),
                "cover": get_value(
                    importance_types["cover"]
                ),
                "total_gain": get_value(
                    importance_types["total_gain"]
                ),
                "total_cover": get_value(
                    importance_types["total_cover"]
                ),
            }
        )

    importance_df = pd.DataFrame(rows)

    for column in (
        "weight",
        "gain",
        "cover",
        "total_gain",
        "total_cover",
    ):
        importance_df[
            f"{column}_normalized"
        ] = normalize_importance(
            importance_df[column].to_numpy(
                dtype=np.float64
            )
        )

    importance_df = importance_df.sort_values(
        "gain",
        ascending=False,
    ).reset_index(drop=True)

    importance_df["gain_rank"] = (
        np.arange(len(importance_df)) + 1
    )

    importance_df["cumulative_gain"] = (
        importance_df["gain_normalized"].cumsum()
    )

    return importance_df


# =============================================================================
# Reports
# =============================================================================

def save_reports(
    importance_df: pd.DataFrame,
    best_parameters: dict[str, Any],
    execution_seconds: float,
) -> dict[str, Any]:
    importance_df.to_csv(
        ALL_IMPORTANCE_PATH,
        index=False,
    )

    top_features_df = importance_df.head(TOP_N).copy()
    top_features_df.to_csv(
        TOP_FEATURES_PATH,
        index=False,
    )

    non_zero_features = int(
        (importance_df["gain"] > 0).sum()
    )
    zero_importance_features = int(
        (importance_df["gain"] == 0).sum()
    )

    threshold_counts: dict[str, int] = {}

    for threshold in CUMULATIVE_THRESHOLDS:
        reached = importance_df[
            importance_df["cumulative_gain"] >= threshold
        ]

        threshold_counts[
            f"features_for_{int(threshold * 100)}_percent_gain"
        ] = (
            int(reached.index[0] + 1)
            if not reached.empty
            else int(len(importance_df))
        )

    summary = {
        "step": 14,
        "pipeline": "XGBoost Feature Importance Analysis",
        "source_model": str(MODEL_PATH),
        "total_features": int(len(importance_df)),
        "non_zero_gain_features": non_zero_features,
        "zero_gain_features": zero_importance_features,
        "top_n_reported": min(
            TOP_N,
            len(importance_df),
        ),
        "cumulative_gain_thresholds": threshold_counts,
        "top_10_features_by_gain": (
            importance_df[
                ["feature", "gain", "gain_normalized"]
            ]
            .head(10)
            .to_dict(orient="records")
        ),
        "best_model_parameters": best_parameters,
        "artifacts": {
            "all_importance": str(
                ALL_IMPORTANCE_PATH
            ),
            "top_features": str(
                TOP_FEATURES_PATH
            ),
            "gain_plot": str(GAIN_PLOT_PATH),
            "weight_plot": str(WEIGHT_PLOT_PATH),
            "cover_plot": str(COVER_PLOT_PATH),
            "cumulative_plot": str(
                CUMULATIVE_PLOT_PATH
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

    return summary


# =============================================================================
# Plotting
# =============================================================================

def plot_top_features(
    importance_df: pd.DataFrame,
    metric: str,
    output_path: Path,
    title: str,
) -> None:
    top_df = (
        importance_df.nlargest(TOP_N, metric)
        .sort_values(metric, ascending=True)
    )

    plt.figure(figsize=(12, 10))
    plt.barh(
        top_df["feature"],
        top_df[metric],
    )
    plt.xlabel(metric.replace("_", " ").title())
    plt.ylabel("Feature")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()


def plot_cumulative_gain(
    importance_df: pd.DataFrame,
) -> None:
    x_values = np.arange(1, len(importance_df) + 1)
    y_values = importance_df[
        "cumulative_gain"
    ].to_numpy()

    plt.figure(figsize=(12, 7))
    plt.plot(x_values, y_values)

    for threshold in CUMULATIVE_THRESHOLDS:
        plt.axhline(
            threshold,
            linestyle="--",
        )

    plt.xlabel("Number of Features")
    plt.ylabel("Cumulative Normalized Gain")
    plt.title(
        "Cumulative XGBoost Gain Importance"
    )
    plt.ylim(0, 1.02)
    plt.tight_layout()
    plt.savefig(
        CUMULATIVE_PLOT_PATH,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()


def create_plots(
    importance_df: pd.DataFrame,
) -> None:
    plot_top_features(
        importance_df,
        "gain",
        GAIN_PLOT_PATH,
        "Top XGBoost Features by Gain",
    )

    plot_top_features(
        importance_df,
        "weight",
        WEIGHT_PLOT_PATH,
        "Top XGBoost Features by Split Count",
    )

    plot_top_features(
        importance_df,
        "cover",
        COVER_PLOT_PATH,
        "Top XGBoost Features by Cover",
    )

    plot_cumulative_gain(importance_df)


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    started = time.perf_counter()

    prepare_directories()
    logger = setup_logging()

    logger.info("=" * 80)
    logger.info(
        "HOUSE PRICES - XGBOOST FEATURE IMPORTANCE ANALYSIS"
    )
    logger.info("=" * 80)

    model, feature_names, best_parameters = (
        load_model_artifact()
    )

    logger.info(
        "Loaded tuned model with %s features",
        len(feature_names),
    )

    importance_df = extract_importance(
        model,
        feature_names,
    )

    create_plots(importance_df)

    execution_seconds = time.perf_counter() - started

    summary = save_reports(
        importance_df,
        best_parameters,
        execution_seconds,
    )

    logger.info(
        "Non-zero gain features: %s",
        summary["non_zero_gain_features"],
    )
    logger.info(
        "Features required for 80%% cumulative gain: %s",
        summary[
            "cumulative_gain_thresholds"
        ]["features_for_80_percent_gain"],
    )
    logger.info(
        "Features required for 90%% cumulative gain: %s",
        summary[
            "cumulative_gain_thresholds"
        ]["features_for_90_percent_gain"],
    )
    logger.info(
        "Features required for 95%% cumulative gain: %s",
        summary[
            "cumulative_gain_thresholds"
        ]["features_for_95_percent_gain"],
    )

    logger.info("Top five features by gain:")

    for row in (
        importance_df[
            ["feature", "gain_normalized"]
        ]
        .head(5)
        .itertuples(index=False)
    ):
        logger.info(
            "%s | normalized gain: %.6f",
            row.feature,
            row.gain_normalized,
        )

    logger.info(
        "All importance report saved to: %s",
        ALL_IMPORTANCE_PATH,
    )
    logger.info(
        "Top-features report saved to: %s",
        TOP_FEATURES_PATH,
    )
    logger.info(
        "Plots saved to: %s",
        PLOTS_DIR,
    )
    logger.info(
        "Execution time: %.2f seconds",
        execution_seconds,
    )
    logger.info("Validation: PASSED")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()