import pandas as pd
from src.data import clean_dataset

def test_clean_dataset_binary_target():
    df = pd.DataFrame({
        "age": [52, 61],
        "sex": [1, 0],
        "chol": [250, 204],
        "target": [0, 2],
    })
    cleaned = clean_dataset(df)
    assert set(cleaned["target"].unique()) == {0, 1}

def test_clean_dataset_replaces_question_mark():
    df = pd.DataFrame({
        "thal": ["?", "2"],
        "target": [1, 0],
    })
    cleaned = clean_dataset(df)
    assert cleaned["thal"].isna().sum() == 1
