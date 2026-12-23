import os
from functools import lru_cache
from typing import Literal
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from ml.predict import predict

YN = Literal["Yes", "No"]
Addon = Literal["Yes", "No", "No internet service"]

class Customer(BaseModel):
    gender: Literal["Female", "Male"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: YN
    Dependents: YN
    tenure: int = Field(ge=0, le=100)
    PhoneService: YN
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Addon
    OnlineBackup: Addon
    DeviceProtection: Addon
    TechSupport: Addon
    StreamingTV: Addon
    StreamingMovies: Addon
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YN
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

app = FastAPI(title="ChurnGuard")
app.add_middleware(CORSMiddleware, allow_origins=[os.getenv("ALLOWED_ORIGIN", "http://localhost:5173")],
                   allow_methods=["*"], allow_headers=["*"])

@lru_cache
def bundle():
    return joblib.load("models/churn.joblib")

@app.post("/predict")
def run(customer: Customer):
    try:
        return predict(bundle(), customer.model_dump())
    except FileNotFoundError:
        raise HTTPException(503, "Model not found. Run: python -m ml.train")
