from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "raw" / "test.csv"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "reports" / "initial_data_summary.csv"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw train and test datasets."""
    return pd.read_csv(TRAIN_PATH), pd.read_csv(TEST_PATH)


def build_column_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Create a compact schema and missing-value report for every column."""
    summary_df = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": df.dtypes.astype(str).values,
            "non_null_count": df.notna().sum().values,
            "missing_count": df.isna().sum().values,
            "missing_pct": (df.isna().mean().mul(100).round(2)).values,
            "unique_count": df.nunique(dropna=False).values,
        }
    )
    return summary_df.sort_values(
        by=["missing_pct", "unique_count"], ascending=[False, True]
    )


def main() -> None:
    train_df, test_df = load_data()

    numeric_columns = train_df.select_dtypes(include="number").columns.tolist()
    categorical_columns = train_df.select_dtypes(exclude="number").columns.tolist()

    print("\n=== DATASET OVERVIEW ===")
    print(f"Train shape             : {train_df.shape}")
    print(f"Test shape              : {test_df.shape}")
    print(f"Numeric columns         : {len(numeric_columns)}")
    print(f"Categorical columns     : {len(categorical_columns)}")
    print(f"Memory usage (MB)       : {train_df.memory_usage(deep=True).sum() / 1024**2:.2f}")

    print("\n=== FIRST FIVE ROWS ===")
    print(train_df.head().to_string())

    print("\n=== TARGET SUMMARY ===")
    print(train_df["SalePrice"].describe().round(2).to_string())

    print("\n=== TOP 15 MISSING COLUMNS ===")
    missing = train_df.isna().mean().mul(100).sort_values(ascending=False)
    print(missing.head(15).round(2).to_string())

    summary_df = build_column_summary(train_df)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nColumn summary saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
