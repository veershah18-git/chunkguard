import pandas as pd
from sklearn.linear_model import LogisticRegression
from ml.pipeline import CAT, NUM, build, clean
from ml.predict import predict

def row(**kw):
    return {**{c: "No" for c in CAT}, **{n: 1 for n in NUM}, **kw}

def test_blank_total_charges_becomes_missing():
    assert clean(pd.DataFrame([row(TotalCharges=" ")])).TotalCharges.isna().all()

def test_predict_returns_valid_result():
    X = clean(pd.DataFrame([row(tenure=1), row(tenure=60)] * 5))
    pipe = build(LogisticRegression()).fit(X, [1, 0] * 5)
    bundle = {"pipeline": pipe, "threshold": 0.5, "background": pipe.named_steps["prep"].transform(X)}
    out = predict(bundle, row(tenure=1))
    assert 0 <= out["probability"] <= 1 and len(out["reasons"]) <= 3
