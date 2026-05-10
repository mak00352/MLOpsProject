from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

RAW_DATA_PATH = DATA_RAW_DIR / "heart_disease.csv"
TRAIN_DATA_PATH = DATA_PROCESSED_DIR / "train.csv"
TEST_DATA_PATH = DATA_PROCESSED_DIR / "test.csv"

MODEL_PATH = MODELS_DIR / "heart_disease_pipeline.joblib"

TARGET_COLUMN = "target"
RANDOM_STATE = 42
TEST_SIZE = 0.2

MLFLOW_EXPERIMENT_NAME = "heart-disease-classification"
