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
from scipy import sparse

try:
    import shap
except ImportError as exc:
    raise ImportError(
        "shap is not installed. Run: pip install shap"
    ) from exc


# =============================================================================
# Configuration
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ENCODING_ROOT = PROJECT_ROOT / "outputs" / "encoding"
ENCODED_DIR = ENCODING_ROOT / "processed"

TRAIN_MATRIX_PATH = ENCODED_DIR / "X_train_encoded.npz"
TRAIN_IDS_PATH = ENCODED_DIR / "train_ids.npy"

MODEL_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "hyperparameter_tuning"
    / "artifacts"
    / "best_xgboost_model.pkl"
)

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "shap"
REPORTS_DIR = OUTPUT_ROOT / "reports"
PLOTS_DIR = OUTPUT_ROOT / "plots"
ARTIFACTS_DIR = OUTPUT_ROOT / "artifacts"
LOGS_DIR = PROJECT_ROOT / "logs"

GLOBAL_IMPORTANCE_PATH = (
    REPORTS_DIR / "01_global_shap_importance.csv"
)
LOCAL_EXPLANATIONS_PATH = (
    REPORTS_DIR / "02_local_explanations.csv"
)
SUMMARY_PATH = REPORTS_DIR / "03_shap_summary.json"

SHAP_VALUES_PATH = ARTIFACTS_DIR / "shap_values.npy"
SHAP_BASE_VALUES_PATH = ARTIFACTS_DIR / "shap_base_values.npy"
SAMPLED_ROW_IDS_PATH = ARTIFACTS_DIR / "sampled_row_ids.npy"

BEESWARM_PLOT_PATH = PLOTS_DIR / "01_shap_beeswarm.png"
BAR_PLOT_PATH = PLOTS_DIR / "02_shap_bar.png"
WATERFALL_PLOT_PATH = PLOTS_DIR / "03_local_waterfall.png"

LOG_PATH = LOGS_DIR / "15_shap_explainability.log"

RANDOM_STATE = 42
MAX_EXPLANATION_ROWS = 500
BACKGROUND_ROWS = 200
TOP_N_FEATURES = 30
TOP_LOCAL_FEATURES = 20
DEPENDENCE_PLOTS_COUNT = 5


# =============================================================================
# Setup
# =============================================================================

def prepare_directories() -> None:
    for directory in (
        REPORTS_DIR,
        PLOTS_DIR,
        ARTIFACTS_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("shap_explainability")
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


def make_unique_feature_names(
    feature_names: list[str],
) -> list[str]:
    counts: dict[str, int] = {}
    unique_names: list[str] = []

    for feature in feature_names:
        count = counts.get(feature, 0)
        counts[feature] = count + 1

        unique_names.append(
            feature if count == 0 else f"{feature}__duplicate_{count}"
        )

    return unique_names


# =============================================================================
# Loading and validation
# =============================================================================

def load_inputs() -> tuple[
    Any,
    list[str],
    bool,
    sparse.csr_matrix,
    np.ndarray,
]:
    for path in (
        MODEL_PATH,
        TRAIN_MATRIX_PATH,
        TRAIN_IDS_PATH,
    ):
        validate_file(path)

    with MODEL_PATH.open("rb") as file:
        artifact = pickle.load(file)

    if not isinstance(artifact, dict):
        raise ValueError(
            "Invalid model artifact: expected dictionary."
        )

    required_keys = {
        "model",
        "feature_names",
        "use_log_target",
    }

    missing_keys = required_keys - set(artifact)

    if missing_keys:
        raise ValueError(
            f"Model artifact is missing keys: {sorted(missing_keys)}"
        )

    model = artifact["model"]
    feature_names = artifact["feature_names"]
    use_log_target = bool(artifact["use_log_target"])

    if not hasattr(model, "get_booster"):
        raise TypeError(
            "Loaded model is not a compatible XGBoost model."
        )

    if not isinstance(feature_names, list):
        raise TypeError(
            "feature_names must be stored as a list."
        )

    X = sparse.load_npz(TRAIN_MATRIX_PATH).tocsr()
    train_ids = np.load(
        TRAIN_IDS_PATH,
        allow_pickle=False,
    )

    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("Training matrix is empty.")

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

    return (
        model,
        make_unique_feature_names(feature_names),
        use_log_target,
        X,
        train_ids,
    )


# =============================================================================
# Sampling
# =============================================================================

def sample_rows(
    X: sparse.csr_matrix,
    train_ids: np.ndarray,
) -> tuple[
    sparse.csr_matrix,
    np.ndarray,
    np.ndarray,
]:
    rng = np.random.default_rng(RANDOM_STATE)

    sample_size = min(
        MAX_EXPLANATION_ROWS,
        X.shape[0],
    )

    selected_indices = np.sort(
        rng.choice(
            X.shape[0],
            size=sample_size,
            replace=False,
        )
    )

    return (
        X[selected_indices],
        train_ids[selected_indices],
        selected_indices,
    )


# =============================================================================
# SHAP computation
# =============================================================================

def build_explainer(
    model: Any,
    X_sample: sparse.csr_matrix,
) -> Any:
    background_size = min(
        BACKGROUND_ROWS,
        X_sample.shape[0],
    )

    background = X_sample[:background_size]

    try:
        return shap.TreeExplainer(model)
    except Exception:
        return shap.Explainer(
            model,
            background,
            algorithm="tree",
        )


def calculate_shap_values(
    explainer: Any,
    X_sample: sparse.csr_matrix,
    feature_names: list[str],
) -> Any:
    try:
        explanation = explainer(X_sample)
    except Exception:
        raw_values = explainer.shap_values(X_sample)

        if isinstance(raw_values, list):
            raw_values = raw_values[0]

        expected_value = getattr(
            explainer,
            "expected_value",
            0.0,
        )

        if isinstance(expected_value, (list, np.ndarray)):
            expected_value = np.asarray(
                expected_value
            ).reshape(-1)[0]

        explanation = shap.Explanation(
            values=np.asarray(raw_values),
            base_values=np.full(
                X_sample.shape[0],
                float(expected_value),
            ),
            data=X_sample.toarray(),
            feature_names=feature_names,
        )

    if getattr(explanation, "feature_names", None) is None:
        explanation.feature_names = feature_names

    if sparse.issparse(explanation.data):
        explanation.data = explanation.data.toarray()

    return explanation


# =============================================================================
# Reporting
# =============================================================================

def create_global_importance(
    explanation: Any,
    feature_names: list[str],
) -> pd.DataFrame:
    values = np.asarray(explanation.values)

    if values.ndim != 2:
        raise ValueError(
            f"Expected 2D SHAP values, received shape {values.shape}."
        )

    mean_abs = np.mean(
        np.abs(values),
        axis=0,
    )
    mean_signed = np.mean(
        values,
        axis=0,
    )

    total = mean_abs.sum()

    normalized = (
        mean_abs / total
        if total > 0
        else np.zeros_like(mean_abs)
    )

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_absolute_shap": mean_abs,
            "mean_signed_shap": mean_signed,
            "normalized_importance": normalized,
        }
    )

    importance_df = importance_df.sort_values(
        "mean_absolute_shap",
        ascending=False,
    ).reset_index(drop=True)

    importance_df["rank"] = (
        np.arange(len(importance_df)) + 1
    )
    importance_df["cumulative_importance"] = (
        importance_df["normalized_importance"].cumsum()
    )

    return importance_df[
        [
            "rank",
            "feature",
            "mean_absolute_shap",
            "mean_signed_shap",
            "normalized_importance",
            "cumulative_importance",
        ]
    ]


def create_local_explanations(
    explanation: Any,
    sampled_ids: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    values = np.asarray(explanation.values)
    data = np.asarray(explanation.data)
    rows: list[dict[str, Any]] = []

    for row_index in range(values.shape[0]):
        top_indices = np.argsort(
            np.abs(values[row_index])
        )[::-1][:TOP_LOCAL_FEATURES]

        for rank, feature_index in enumerate(
            top_indices,
            start=1,
        ):
            rows.append(
                {
                    "Id": sampled_ids[row_index],
                    "local_rank": rank,
                    "feature": feature_names[
                        feature_index
                    ],
                    "feature_value": data[
                        row_index,
                        feature_index,
                    ],
                    "shap_value": values[
                        row_index,
                        feature_index,
                    ],
                    "absolute_shap_value": abs(
                        values[
                            row_index,
                            feature_index,
                        ]
                    ),
                    "direction": (
                        "increases_prediction"
                        if values[
                            row_index,
                            feature_index,
                        ] >= 0
                        else "decreases_prediction"
                    ),
                }
            )

    return pd.DataFrame(rows)


def save_artifacts(
    explanation: Any,
    sampled_ids: np.ndarray,
) -> None:
    np.save(
        SHAP_VALUES_PATH,
        np.asarray(explanation.values),
        allow_pickle=False,
    )

    np.save(
        SHAP_BASE_VALUES_PATH,
        np.asarray(explanation.base_values),
        allow_pickle=False,
    )

    np.save(
        SAMPLED_ROW_IDS_PATH,
        sampled_ids,
        allow_pickle=False,
    )


# =============================================================================
# Plotting
# =============================================================================

def create_beeswarm_plot(
    explanation: Any,
) -> None:
    plt.figure()
    shap.plots.beeswarm(
        explanation,
        max_display=TOP_N_FEATURES,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(
        BEESWARM_PLOT_PATH,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()


def create_bar_plot(
    explanation: Any,
) -> None:
    plt.figure()
    shap.plots.bar(
        explanation,
        max_display=TOP_N_FEATURES,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(
        BAR_PLOT_PATH,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()


def create_waterfall_plot(
    explanation: Any,
) -> None:
    plt.figure()
    shap.plots.waterfall(
        explanation[0],
        max_display=TOP_LOCAL_FEATURES,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(
        WATERFALL_PLOT_PATH,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()


def create_dependence_plots(
    explanation: Any,
    global_importance_df: pd.DataFrame,
) -> list[str]:
    plot_paths: list[str] = []

    top_features = (
        global_importance_df["feature"]
        .head(DEPENDENCE_PLOTS_COUNT)
        .tolist()
    )

    for index, feature in enumerate(
        top_features,
        start=1,
    ):
        output_path = (
            PLOTS_DIR
            / f"{index + 3:02d}_dependence_{index}.png"
        )

        plt.figure()
        shap.plots.scatter(
            explanation[:, feature],
            show=False,
        )
        plt.tight_layout()
        plt.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight",
        )
        plt.close()

        plot_paths.append(str(output_path))

    return plot_paths


# =============================================================================
# Summary
# =============================================================================

def save_summary(
    global_importance_df: pd.DataFrame,
    sampled_rows: int,
    total_rows: int,
    use_log_target: bool,
    dependence_plot_paths: list[str],
    execution_seconds: float,
) -> None:
    summary = {
        "step": 15,
        "pipeline": "SHAP Explainability",
        "source_model": str(MODEL_PATH),
        "target_space": (
            "log1p_sale_price"
            if use_log_target
            else "sale_price"
        ),
        "data": {
            "total_training_rows": total_rows,
            "explained_rows": sampled_rows,
            "maximum_explanation_rows": (
                MAX_EXPLANATION_ROWS
            ),
        },
        "top_10_global_features": (
            global_importance_df[
                [
                    "feature",
                    "mean_absolute_shap",
                    "normalized_importance",
                ]
            ]
            .head(10)
            .to_dict(orient="records")
        ),
        "artifacts": {
            "global_importance": str(
                GLOBAL_IMPORTANCE_PATH
            ),
            "local_explanations": str(
                LOCAL_EXPLANATIONS_PATH
            ),
            "shap_values": str(
                SHAP_VALUES_PATH
            ),
            "shap_base_values": str(
                SHAP_BASE_VALUES_PATH
            ),
            "sampled_row_ids": str(
                SAMPLED_ROW_IDS_PATH
            ),
            "beeswarm_plot": str(
                BEESWARM_PLOT_PATH
            ),
            "bar_plot": str(BAR_PLOT_PATH),
            "waterfall_plot": str(
                WATERFALL_PLOT_PATH
            ),
            "dependence_plots": (
                dependence_plot_paths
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
        "HOUSE PRICES - SHAP EXPLAINABILITY PIPELINE"
    )
    logger.info("=" * 80)

    (
        model,
        feature_names,
        use_log_target,
        X,
        train_ids,
    ) = load_inputs()

    logger.info("Training shape: %s", X.shape)
    logger.info(
        "Model output space: %s",
        "log1p(SalePrice)"
        if use_log_target
        else "SalePrice",
    )

    X_sample, sampled_ids, sampled_indices = sample_rows(
        X,
        train_ids,
    )

    logger.info(
        "Rows selected for SHAP analysis: %s",
        X_sample.shape[0],
    )

    explainer = build_explainer(
        model,
        X_sample,
    )

    explanation = calculate_shap_values(
        explainer,
        X_sample,
        feature_names,
    )

    global_importance_df = create_global_importance(
        explanation,
        feature_names,
    )

    local_explanations_df = (
        create_local_explanations(
            explanation,
            sampled_ids,
            feature_names,
        )
    )

    global_importance_df.to_csv(
        GLOBAL_IMPORTANCE_PATH,
        index=False,
    )

    local_explanations_df.to_csv(
        LOCAL_EXPLANATIONS_PATH,
        index=False,
    )

    save_artifacts(
        explanation,
        sampled_ids,
    )

    create_beeswarm_plot(explanation)
    create_bar_plot(explanation)
    create_waterfall_plot(explanation)

    dependence_plot_paths = create_dependence_plots(
        explanation,
        global_importance_df,
    )

    execution_seconds = time.perf_counter() - started

    save_summary(
        global_importance_df,
        X_sample.shape[0],
        X.shape[0],
        use_log_target,
        dependence_plot_paths,
        execution_seconds,
    )

    logger.info("Top five SHAP features:")

    for row in (
        global_importance_df[
            ["feature", "normalized_importance"]
        ]
        .head(5)
        .itertuples(index=False)
    ):
        logger.info(
            "%s | normalized SHAP importance: %.6f",
            row.feature,
            row.normalized_importance,
        )

    logger.info(
        "Global importance saved to: %s",
        GLOBAL_IMPORTANCE_PATH,
    )
    logger.info(
        "Local explanations saved to: %s",
        LOCAL_EXPLANATIONS_PATH,
    )
    logger.info(
        "SHAP plots saved to: %s",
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