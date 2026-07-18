
from __future__ import annotations

import hashlib
import json
import logging
import pickle
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np


# =============================================================================
# Configuration
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_SOURCE_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "hyperparameter_tuning"
    / "artifacts"
)

ENCODING_ARTIFACTS_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "encoding"
    / "artifacts"
)

MODEL_PICKLE_SOURCE = (
    MODEL_SOURCE_DIR / "best_xgboost_model.pkl"
)
MODEL_JSON_SOURCE = (
    MODEL_SOURCE_DIR / "best_xgboost_model.json"
)
BEST_PARAMS_SOURCE = (
    MODEL_SOURCE_DIR / "best_parameters.json"
)

FEATURE_NAMES_SOURCE = (
    ENCODING_ARTIFACTS_DIR
    / "encoded_feature_names.json"
)
ENCODING_SCHEMA_SOURCE = (
    ENCODING_ARTIFACTS_DIR
    / "encoding_schema.json"
)

OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "model_package"
BUNDLE_DIR = OUTPUT_ROOT / "house_prices_xgboost_bundle"
MODEL_DIR = BUNDLE_DIR / "model"
SCHEMA_DIR = BUNDLE_DIR / "schema"
METADATA_DIR = BUNDLE_DIR / "metadata"
LOGS_DIR = PROJECT_ROOT / "logs"

MODEL_PICKLE_DESTINATION = (
    MODEL_DIR / "house_prices_xgboost.pkl"
)
MODEL_JSON_DESTINATION = (
    MODEL_DIR / "house_prices_xgboost.json"
)
BEST_PARAMS_DESTINATION = (
    METADATA_DIR / "best_parameters.json"
)
FEATURE_NAMES_DESTINATION = (
    SCHEMA_DIR / "encoded_feature_names.json"
)
ENCODING_SCHEMA_DESTINATION = (
    SCHEMA_DIR / "encoding_schema.json"
)

MANIFEST_PATH = METADATA_DIR / "model_manifest.json"
CHECKSUMS_PATH = METADATA_DIR / "checksums.sha256"
README_PATH = BUNDLE_DIR / "README.txt"
ZIP_PATH = OUTPUT_ROOT / "house_prices_xgboost_bundle.zip"
LOG_PATH = LOGS_DIR / "16_model_packaging.log"

PACKAGE_VERSION = "1.0.0"
MODEL_NAME = "house-prices-xgboost"
TARGET_COLUMN = "SalePrice"
ID_COLUMN = "Id"


# =============================================================================
# Setup
# =============================================================================

def prepare_directories() -> None:
    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)

    for directory in (
        MODEL_DIR,
        SCHEMA_DIR,
        METADATA_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("model_packaging")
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
            f"Required source file not found: {path}"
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


def calculate_sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


# =============================================================================
# Validation
# =============================================================================

def validate_model_artifact() -> dict[str, Any]:
    validate_file(MODEL_PICKLE_SOURCE)

    with MODEL_PICKLE_SOURCE.open("rb") as file:
        artifact = pickle.load(file)

    if not isinstance(artifact, dict):
        raise ValueError(
            "Model pickle must contain a dictionary."
        )

    required_keys = {
        "model",
        "use_log_target",
        "feature_names",
        "best_parameters",
    }

    missing_keys = required_keys - set(artifact)

    if missing_keys:
        raise ValueError(
            f"Model artifact is missing keys: "
            f"{sorted(missing_keys)}"
        )

    model = artifact["model"]
    feature_names = artifact["feature_names"]

    if not hasattr(model, "predict"):
        raise TypeError(
            "Stored model does not provide predict()."
        )

    if not hasattr(model, "get_booster"):
        raise TypeError(
            "Stored model is not an XGBoost model."
        )

    if not isinstance(feature_names, list):
        raise TypeError(
            "feature_names must be a list."
        )

    if not feature_names:
        raise ValueError(
            "feature_names cannot be empty."
        )

    return artifact


def validate_schema(
    artifact: dict[str, Any],
) -> tuple[list[str], Any]:
    feature_names = load_json(
        FEATURE_NAMES_SOURCE
    )
    encoding_schema = load_json(
        ENCODING_SCHEMA_SOURCE
    )

    if not isinstance(feature_names, list):
        raise TypeError(
            "Encoded feature names must be a list."
        )

    if feature_names != artifact["feature_names"]:
        raise ValueError(
            "Feature names in the model artifact do not "
            "match the encoding artifact."
        )

    return feature_names, encoding_schema


# =============================================================================
# Packaging
# =============================================================================

def copy_artifacts() -> None:
    sources_and_destinations = (
        (
            MODEL_PICKLE_SOURCE,
            MODEL_PICKLE_DESTINATION,
        ),
        (
            MODEL_JSON_SOURCE,
            MODEL_JSON_DESTINATION,
        ),
        (
            BEST_PARAMS_SOURCE,
            BEST_PARAMS_DESTINATION,
        ),
        (
            FEATURE_NAMES_SOURCE,
            FEATURE_NAMES_DESTINATION,
        ),
        (
            ENCODING_SCHEMA_SOURCE,
            ENCODING_SCHEMA_DESTINATION,
        ),
    )

    for source, destination in (
        sources_and_destinations
    ):
        validate_file(source)
        shutil.copy2(source, destination)


def create_manifest(
    artifact: dict[str, Any],
    feature_names: list[str],
    encoding_schema: Any,
) -> dict[str, Any]:
    model = artifact["model"]

    manifest = {
        "package_version": PACKAGE_VERSION,
        "model_name": MODEL_NAME,
        "model_type": type(model).__name__,
        "framework": "xgboost",
        "task": "regression",
        "target_column": TARGET_COLUMN,
        "id_column": ID_COLUMN,
        "target_transformation": (
            "log1p"
            if artifact["use_log_target"]
            else "none"
        ),
        "prediction_inverse_transformation": (
            "expm1"
            if artifact["use_log_target"]
            else "none"
        ),
        "feature_count": len(feature_names),
        "feature_names_file": str(
            FEATURE_NAMES_DESTINATION.relative_to(
                BUNDLE_DIR
            )
        ),
        "encoding_schema_file": str(
            ENCODING_SCHEMA_DESTINATION.relative_to(
                BUNDLE_DIR
            )
        ),
        "model_files": {
            "pickle": str(
                MODEL_PICKLE_DESTINATION.relative_to(
                    BUNDLE_DIR
                )
            ),
            "native_xgboost_json": str(
                MODEL_JSON_DESTINATION.relative_to(
                    BUNDLE_DIR
                )
            ),
        },
        "best_parameters_file": str(
            BEST_PARAMS_DESTINATION.relative_to(
                BUNDLE_DIR
            )
        ),
        "best_parameters": artifact[
            "best_parameters"
        ],
        "schema_summary": {
            "encoding_schema_type": type(
                encoding_schema
            ).__name__,
        },
        "runtime_requirements": {
            "python": ">=3.10",
            "numpy": "required",
            "scipy": "required",
            "scikit_learn": "required",
            "xgboost": "required",
        },
        "prediction_contract": {
            "input": (
                "CSR sparse matrix with columns in the "
                "exact encoded feature order."
            ),
            "output": (
                "Non-negative predicted SalePrice values."
            ),
        },
    }

    with MANIFEST_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            sanitize_json(manifest),
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    return manifest


def create_readme(
    manifest: dict[str, Any],
) -> None:
    content = f"""
HOUSE PRICES XGBOOST MODEL BUNDLE
================================

Model name:
{manifest["model_name"]}

Package version:
{manifest["package_version"]}

Task:
Regression

Target:
{manifest["target_column"]}

Number of encoded features:
{manifest["feature_count"]}

Target transformation:
{manifest["target_transformation"]}

Prediction flow:
1. Apply the same missing-value pipeline.
2. Apply the same feature-engineering pipeline.
3. Apply the saved categorical encoding schema.
4. Reorder columns using schema/encoded_feature_names.json.
5. Load model/house_prices_xgboost.pkl.
6. Call model.predict() on the encoded sparse matrix.
7. Apply numpy.expm1() when target transformation is log1p.
8. Clip predictions at zero.

Important:
This package contains model and encoding metadata.
Raw CSV rows must not be passed directly into the model.
They must first pass through the exact preprocessing pipeline.

Primary model:
model/house_prices_xgboost.pkl

Portable native model:
model/house_prices_xgboost.json

Manifest:
metadata/model_manifest.json

Checksums:
metadata/checksums.sha256
""".strip()

    README_PATH.write_text(
        content,
        encoding="utf-8",
    )


def create_checksums() -> dict[str, str]:
    checksums: dict[str, str] = {}

    files = sorted(
        path
        for path in BUNDLE_DIR.rglob("*")
        if path.is_file()
        and path != CHECKSUMS_PATH
    )

    lines: list[str] = []

    for path in files:
        relative_path = path.relative_to(BUNDLE_DIR)
        checksum = calculate_sha256(path)

        checksums[str(relative_path)] = checksum
        lines.append(
            f"{checksum}  {relative_path.as_posix()}"
        )

    CHECKSUMS_PATH.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    return checksums


def validate_packaged_model() -> None:
    validate_file(MODEL_PICKLE_DESTINATION)

    with MODEL_PICKLE_DESTINATION.open("rb") as file:
        artifact = pickle.load(file)

    model = artifact["model"]
    feature_names = artifact["feature_names"]

    if len(feature_names) == 0:
        raise ValueError(
            "Packaged model has no feature names."
        )

    if not hasattr(model, "predict"):
        raise TypeError(
            "Packaged model cannot make predictions."
        )


def create_zip() -> None:
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    with zipfile.ZipFile(
        ZIP_PATH,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as archive:
        for path in sorted(
            BUNDLE_DIR.rglob("*")
        ):
            if path.is_file():
                archive.write(
                    path,
                    arcname=path.relative_to(
                        OUTPUT_ROOT
                    ),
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
        "HOUSE PRICES - FINAL MODEL SAVING AND PACKAGING"
    )
    logger.info("=" * 80)

    artifact = validate_model_artifact()
    feature_names, encoding_schema = (
        validate_schema(artifact)
    )

    logger.info(
        "Validated tuned model with %s features",
        len(feature_names),
    )

    copy_artifacts()

    manifest = create_manifest(
        artifact,
        feature_names,
        encoding_schema,
    )

    create_readme(manifest)
    checksums = create_checksums()
    validate_packaged_model()
    create_zip()

    execution_seconds = (
        time.perf_counter() - started
    )

    logger.info(
        "Packaged files with checksums: %s",
        len(checksums),
    )
    logger.info(
        "Bundle directory: %s",
        BUNDLE_DIR,
    )
    logger.info(
        "ZIP package: %s",
        ZIP_PATH,
    )
    logger.info(
        "ZIP size: %.2f MB",
        ZIP_PATH.stat().st_size / (1024 * 1024),
    )
    logger.info(
        "Execution time: %.2f seconds",
        execution_seconds,
    )
    logger.info("Validation: PASSED")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()