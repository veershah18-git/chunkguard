import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CAT = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
       "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
       "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]

def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Blank strings (new customers) become NaN; the pipeline imputes them.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df[NUM + CAT]

def build(model, sampler=None) -> Pipeline:
    # Fitted inside each CV fold, so test rows never influence preprocessing (no leakage).
    prep = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
    ])
    # imblearn applies SMOTE only during fit, never to validation data.
    return Pipeline([("prep", prep), ("sample", sampler or "passthrough"), ("model", model)])
