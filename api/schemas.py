from pydantic import BaseModel

class HeartDiseaseRequest(BaseModel):
    age: float
    sex: float
    cp: float
    trestbps: float
    chol: float
    fbs: float
    restecg: float
    thalach: float
    exang: float
    oldpeak: float
    slope: float
    ca: float
    thal: float

class PredictionResponse(BaseModel):
    prediction: int
    confidence: float
    risk_label: str
