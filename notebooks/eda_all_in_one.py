import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path.cwd()
DATA_PATH = BASE_DIR / "data" / "raw" / "heart_disease.csv"
OUTPUT_DIR = BASE_DIR / "screenshots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run `python -m src.data` first."
        )

    df = pd.read_csv(DATA_PATH)

    print("\n===== DATASET SHAPE =====")
    print(df.shape)

    print("\n===== COLUMN NAMES =====")
    print(df.columns.tolist())

    print("\n===== MISSING VALUES SUMMARY =====")
    missing = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percent": (df.isna().sum() / len(df) * 100).round(2)
    })
    print(missing)
    missing.to_csv(OUTPUT_DIR / "missing_values_summary.csv")

    target_col = "target"
    if target_col not in df.columns:
        raise ValueError("Target column 'target' not found in dataset.")

    # Class balance plot
    plt.figure(figsize=(7, 5))
    ax = sns.countplot(x=target_col, data=df, palette="Set2")
    plt.title("Class Balance", fontsize=14)
    plt.xlabel("Target Class")
    plt.ylabel("Count")
    for container in ax.containers:
        ax.bar_label(container)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_balance.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Histograms for all numeric columns
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if numeric_cols:
        df[numeric_cols].hist(figsize=(16, 12), bins=15, edgecolor="black")
        plt.suptitle("Histograms of Numeric Features", fontsize=16)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "histograms.png", dpi=300, bbox_inches="tight")
        plt.close()

    # Correlation heatmap
    corr = df.corr(numeric_only=True)
    plt.figure(figsize=(12, 8))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
    plt.title("Correlation Heatmap", fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("\nEDA files saved in:", OUTPUT_DIR)
    print("- missing_values_summary.csv")
    print("- class_balance.png")
    print("- histograms.png")
    print("- correlation_heatmap.png")


if __name__ == "__main__":
    main()
