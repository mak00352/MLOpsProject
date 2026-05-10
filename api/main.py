import logging
from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator
from api.schemas import HeartDiseaseRequest, PredictionResponse
from src.infer import predict_single

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("heart-disease-api")

app = FastAPI(title="Heart Disease Prediction API", version="1.0.0")
Instrumentator().instrument(app).expose(app)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionResponse)
def predict(request: HeartDiseaseRequest):
    payload = request.model_dump()
    logger.info("Received prediction request: %s", payload)
    result = predict_single(payload)
    logger.info("Prediction response: %s", result)
    return result
