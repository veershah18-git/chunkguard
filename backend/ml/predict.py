import numpy as np
import pandas as pd
import shap
from .pipeline import CAT, clean

LABELS = {"tenure": "Length of time as a customer", "Contract": "Contract type",
          "MonthlyCharges": "Monthly bill", "TotalCharges": "Total amount billed",
          "InternetService": "Internet service", "PaymentMethod": "Payment method",
          "TechSupport": "Tech support", "OnlineSecurity": "Online security"}
ACTIONS = {"Contract": "Offer a discount for moving to a one or two year contract.",
           "tenure": "Schedule an onboarding check-in call.",
           "MonthlyCharges": "Review the plan and offer a better-value bundle.",
           "TechSupport": "Offer a free trial of tech support.",
           "OnlineSecurity": "Offer a free trial of online security.",
           "PaymentMethod": "Encourage automatic payment with a small credit."}

def explainer(model, background):
    if hasattr(model, "coef_"):
        return shap.LinearExplainer(model, background)
    return shap.TreeExplainer(model)

def predict(bundle: dict, customer: dict) -> dict:
    pipe = bundle["pipeline"]
    X = clean(pd.DataFrame([customer]))
    prob = float(pipe.predict_proba(X)[0, 1])
    Xt = pipe.named_steps["prep"].transform(X)
    values = np.asarray(explainer(pipe.named_steps["model"], bundle["background"]).shap_values(Xt))
    if values.ndim == 3:  # random forest: one set per class
        values = values[:, :, 1]
    totals: dict[str, float] = {}
    for name, v in zip(pipe.named_steps["prep"].get_feature_names_out(), values[0]):
        kind, col = name.split("__", 1)
        col = col.split("_", 1)[0] if kind == "cat" else col
        totals[col] = totals.get(col, 0) + float(v)  # merge one-hot columns
    top = [c for c, v in sorted(totals.items(), key=lambda t: -t[1]) if v > 0][:3]
    reasons = [f"{LABELS.get(c, c)} ({customer[c] if c in CAT else X[c].iloc[0]}) raises the risk." for c in top]
    at_risk = prob >= bundle["threshold"]
    action = (ACTIONS.get(top[0] if top else "", "Contact the customer with a loyalty offer.")
              if at_risk else "No retention offer needed right now.")
    return {"probability": prob, "threshold": bundle["threshold"], "at_risk": at_risk,
            "reasons": reasons, "action": action}
