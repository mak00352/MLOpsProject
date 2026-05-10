import pandas as pd
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo

from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    TEST_DATA_PATH,
    TEST_SIZE,
    TRAIN_DATA_PATH,
    RANDOM_STATE,
)
from src.utils import ensure_directories

def download_dataset() -> pd.DataFrame:
    ensure_directories([DATA_RAW_DIR, DATA_PROCESSED_DIR])
    heart_disease = fetch_ucirepo(id=45)
    X = heart_disease.data.features.copy()
    y = heart_disease.data.targets.copy()
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    df = X.copy()
    df[TARGET_COLUMN] = y
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    if TARGET_COLUMN not in df.columns:
        df = df.rename(columns={df.columns[-1]: TARGET_COLUMN})
    df.to_csv(RAW_DATA_PATH, index=False)
    return df

def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = [str(c).strip().lower() for c in cleaned.columns]
    for col in cleaned.columns:
        if cleaned[col].dtype == "object":
            cleaned[col] = cleaned[col].replace("?", pd.NA)
    cleaned[TARGET_COLUMN] = pd.to_numeric(cleaned[TARGET_COLUMN], errors="coerce")
    cleaned = cleaned.dropna(subset=[TARGET_COLUMN])
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)
    cleaned[TARGET_COLUMN] = (cleaned[TARGET_COLUMN] > 0).astype(int)
    return cleaned

def split_and_save(df: pd.DataFrame):
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[TARGET_COLUMN],
    )
    train_df.to_csv(TRAIN_DATA_PATH, index=False)
    test_df.to_csv(TEST_DATA_PATH, index=False)
    return train_df, test_df

if __name__ == "__main__":
    df = download_dataset()
    df = clean_dataset(df)
    split_and_save(df)
