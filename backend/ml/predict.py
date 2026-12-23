import numpy as np
import pandas as pd
import xgboost as xgb
from .pipeline import CAT, clean

LABELS = {
    "tenure": "Length of time as a customer",
    "Contract": "Contract type",
    "MonthlyCharges": "Monthly bill",
    "TotalCharges": "Total amount billed",
    "InternetService": "Internet service",
    "PaymentMethod": "Payment method",
    "TechSupport": "Tech support",
    "OnlineSecurity": "Online security"
}

ACTIONS = {
    "Contract": "Offer a discount for moving to a one or two year contract.",
    "tenure": "Schedule an onboarding check-in call.",
    "MonthlyCharges": "Review the plan and offer a better-value bundle.",
    "TechSupport": "Offer a free trial of tech support.",
    "OnlineSecurity": "Offer a free trial of online security.",
    "PaymentMethod": "Encourage automatic payment with a small credit."
}

def predict(bundle: dict, customer: dict) -> dict:
    pipe = bundle["pipeline"]

    X = clean(pd.DataFrame([customer]))
    prob = float(pipe.predict_proba(X)[0, 1])

    Xt = pipe.named_steps["prep"].transform(X)
    model = pipe.named_steps["model"]

    values = model.get_booster().predict(
        xgb.DMatrix(Xt),
        pred_contribs=True
    )

    values = values[:, :-1]

    totals = {}

    for name, v in zip(
        pipe.named_steps["prep"].get_feature_names_out(),
        values[0]
    ):
        kind, col = name.split("__", 1)

        if kind == "cat":
            col = col.split("_", 1)[0]

        totals[col] = totals.get(col, 0) + float(v)

    top = [
        c for c, v in sorted(
            totals.items(),
            key=lambda t: -t[1]
        ) if v > 0
    ][:3]

    reasons = [
        f"{LABELS.get(c, c)} ({customer[c] if c in CAT else X[c].iloc[0]}) raises the risk."
        for c in top
    ]

    at_risk = prob >= bundle["threshold"]

    action = (
        ACTIONS.get(
            top[0] if top else "",
            "Contact the customer with a loyalty offer."
        )
        if at_risk
        else "No retention offer needed right now."
    )

    return {
        "probability": prob,
        "threshold": bundle["threshold"],
        "at_risk": at_risk,
        "reasons": reasons,
        "action": action
    }