from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

TRAIN_PATH = RAW_DATA_DIR / "train.csv"
TEST_PATH = RAW_DATA_DIR / "test.csv"
SUBMISSION_PATH = RAW_DATA_DIR / "sample_submission.csv"
DESCRIPTION_PATH = RAW_DATA_DIR / "data_description.txt"


def validate_required_files() -> None:
    """Raise an error when any required Kaggle file is missing."""
    required_files = [
        TRAIN_PATH,
        TEST_PATH,
        SUBMISSION_PATH,
        DESCRIPTION_PATH,
    ]
    missing_files = [path for path in required_files if not path.exists()]
    if missing_files:
        formatted = "\n".join(f"- {path}" for path in missing_files)
        raise FileNotFoundError(f"Required files are missing:\n{formatted}")


def validate_dataset_schema() -> None:
    """Validate basic shapes, target placement, IDs, and submission schema."""
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    submission_df = pd.read_csv(SUBMISSION_PATH)

    if "SalePrice" not in train_df.columns:
        raise ValueError("SalePrice is missing from train.csv")
    if "SalePrice" in test_df.columns:
        raise ValueError("SalePrice must not be present in test.csv")
    if list(submission_df.columns) != ["Id", "SalePrice"]:
        raise ValueError("sample_submission.csv must contain [Id, SalePrice]")
    if train_df["Id"].duplicated().any():
        raise ValueError("Duplicate Id values found in train.csv")
    if test_df["Id"].duplicated().any():
        raise ValueError("Duplicate Id values found in test.csv")
    if len(test_df) != len(submission_df):
        raise ValueError("test.csv and sample_submission.csv row counts differ")

    print("Dataset validation successful.")
    print(f"Train shape       : {train_df.shape}")
    print(f"Test shape        : {test_df.shape}")
    print(f"Submission shape  : {submission_df.shape}")
    print(f"Train missing     : {int(train_df.isna().sum().sum())}")
    print(f"Test missing      : {int(test_df.isna().sum().sum())}")
    print(f"Duplicate train Id: {int(train_df['Id'].duplicated().sum())}")
    print(f"Duplicate test Id : {int(test_df['Id'].duplicated().sum())}")


def main() -> None:
    validate_required_files()
    validate_dataset_schema()


if __name__ == "__main__":
    main()
