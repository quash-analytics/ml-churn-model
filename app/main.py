from fastapi import FastAPI
from pydantic import BaseModel
import pickle, pathlib
import pandas as pd

MODEL_PATH = pathlib.Path(__file__).parent / "model" / "churn_model" / "churn_model.pkl"
with open(MODEL_PATH, "rb") as f:
    _bundle = pickle.load(f)

pipeline  = _bundle["pipeline"]
model     = _bundle["model"]
threshold = _bundle["threshold"]

app = FastAPI()


class CustomerIn(BaseModel):
    tenure: float
    MonthlyCharges: float
    TotalCharges: float
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    charges_per_tenure: float
    addon_count: int
    charges_gap: float


class PredictionOut(BaseModel):
    churn: bool
    churn_probability: float


@app.get("/")
def home():
    return {"health_check": "OK", "model": "churn_xgboost_tuned", "threshold": threshold}


@app.post("/predict", response_model=PredictionOut)
def predict(payload: CustomerIn):
    X = pd.DataFrame([payload.model_dump()])
    X_transformed = pipeline.transform(X)
    prob = float(model.predict_proba(X_transformed)[0, 1])
    return {"churn": prob >= threshold, "churn_probability": round(prob, 4)}
