import joblib
import pandas as pd
from src.config import MODEL_PATH

def load_model():
    return joblib.load(MODEL_PATH)

def predict_single(payload: dict) -> dict:
    model = load_model()
    df = pd.DataFrame([payload])
    pred = int(model.predict(df)[0])
    proba = float(model.predict_proba(df)[0][1])
    return {
        "prediction": pred,
        "confidence": round(proba, 4),
        "risk_label": "disease" if pred == 1 else "no_disease",
    }
