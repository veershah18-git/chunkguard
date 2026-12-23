
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    cross_val_predict,
    train_test_split,
)
from xgboost import XGBClassifier

from .pipeline import build, clean


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

COST_MISS = 500
COST_OFFER = 50

RANDOM_STATE = 42

DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = "models/churn.joblib"
REPORT_DIR = "reports"

os.makedirs("models", exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# --------------------------------------------------
# 2. SHAP EXPLAINER
# --------------------------------------------------

def explainer(model, background):
    """
    Creates the appropriate SHAP explainer
    based on the selected machine learning model.
    """

    if hasattr(model, "coef_"):
        return shap.LinearExplainer(model, background)

    return shap.TreeExplainer(model)


# --------------------------------------------------
# 3. LOAD DATASET
# --------------------------------------------------

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

X = clean(df)
y = (df["Churn"] == "Yes").astype(int)

Xtr, Xte, ytr, yte = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=RANDOM_STATE,
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)


# --------------------------------------------------
# 4. DEFINE MACHINE LEARNING MODELS
# --------------------------------------------------

def models(weighted=False):

    w = "balanced" if weighted else None

    ratio = (
        (ytr == 0).sum() / (ytr == 1).sum()
        if weighted else 1
    )

    return {
        "logistic": LogisticRegression(
            max_iter=2000,
            class_weight=w,
        ),

        "forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight=w,
            random_state=RANDOM_STATE,
        ),

        "xgboost": XGBClassifier(
            max_depth=3,
            learning_rate=0.05,
            scale_pos_weight=ratio,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=1,
        ),
    }


# --------------------------------------------------
# 5. COMPARE MODELS AND IMBALANCE STRATEGIES
# --------------------------------------------------

print("\nComparing machine learning models...")

rows = []

for strategy in ["none", "class_weight", "smote"]:

    for name, model in models(
        strategy == "class_weight"
    ).items():

        sampler = (
            SMOTE(random_state=RANDOM_STATE)
            if strategy == "smote"
            else None
        )

        pipe = build(model, sampler)

        scores = cross_validate(
            pipe,
            Xtr,
            ytr,
            cv=cv,
            scoring=[
                "precision",
                "recall",
                "f1",
                "roc_auc",
            ],
            n_jobs=1,
        )

        rows.append({
            "model": name,
            "imbalance": strategy,
            **{
                key[5:]: value.mean()
                for key, value in scores.items()
                if key.startswith("test_")
            },
        })


table = pd.DataFrame(rows).round(3)

table.to_csv(
    os.path.join(REPORT_DIR, "comparison.csv"),
    index=False,
)

print("\nMODEL COMPARISON")
print(table.to_string(index=False))


# --------------------------------------------------
# 6. SELECT BEST MODEL
# --------------------------------------------------

best = (
    table[table["imbalance"] == "none"]
    .sort_values("roc_auc")
    .iloc[-1]["model"]
)

print("\nBest model:", best)


# --------------------------------------------------
# 7. HYPERPARAMETER TUNING
# --------------------------------------------------

grids = {

    "logistic": {
        "model__C": [
            0.01,
            0.1,
            0.3,
            1,
            3,
            10,
        ],
    },

    "forest": {
        "model__max_depth": [
            4,
            8,
            12,
            None,
        ],

        "model__min_samples_leaf": [
            1,
            5,
            20,
        ],
    },

    "xgboost": {
        "model__max_depth": [
            2,
            3,
            5,
        ],

        "model__learning_rate": [
            0.01,
            0.05,
            0.1,
        ],

        "model__n_estimators": [
            100,
            300,
            500,
        ],
    },
}


print("\nTuning model parameters...")

search = RandomizedSearchCV(
    build(models()[best]),
    grids[best],
    n_iter=6,
    cv=cv,
    scoring="roc_auc",
    random_state=RANDOM_STATE,
    n_jobs=1,
)

search.fit(Xtr, ytr)

pipe = search.best_estimator_

print("Best parameters:", search.best_params_)


# --------------------------------------------------
# 8. FIND OPTIMAL CLASSIFICATION THRESHOLD
# --------------------------------------------------

print("\nFinding optimal threshold...")

oof = cross_val_predict(
    pipe,
    Xtr,
    ytr,
    cv=cv,
    method="predict_proba",
    n_jobs=1,
)[:, 1]


def calculate_cost(threshold):

    missed_customers = (
        (oof < threshold) & (ytr.to_numpy() == 1)
    ).sum()

    offered_customers = (
        (oof >= threshold)
    ).sum()

    return (
        COST_MISS * missed_customers
        + COST_OFFER * offered_customers
    )


threshold = float(
    min(
        np.arange(0.05, 0.95, 0.01),
        key=calculate_cost,
    )
)

print("Optimal threshold:", round(threshold, 2))


# --------------------------------------------------
# 9. TEST MODEL PERFORMANCE
# --------------------------------------------------

print("\nEvaluating final model...")

prob = pipe.predict_proba(Xte)[:, 1]

pred = (prob >= threshold).astype(int)

precision = precision_score(
    yte,
    pred,
    zero_division=0,
)

recall = recall_score(
    yte,
    pred,
    zero_division=0,
)

f1 = f1_score(
    yte,
    pred,
    zero_division=0,
)

auc = roc_auc_score(yte, prob)


print("\nFINAL MODEL RESULTS")

print("Model:", best)
print("Threshold:", round(threshold, 2))
print("Precision:", round(precision, 3))
print("Recall:", round(recall, 3))
print("F1 Score:", round(f1, 3))
print("ROC AUC:", round(auc, 3))


# --------------------------------------------------
# 10. CONFUSION MATRIX
# --------------------------------------------------

ConfusionMatrixDisplay.from_predictions(
    yte,
    pred,
)

plt.title("Churn Prediction - Confusion Matrix")

plt.savefig(
    os.path.join(REPORT_DIR, "confusion.png"),
    bbox_inches="tight",
)

plt.close()


# --------------------------------------------------
# 11. PRECISION-RECALL CURVE
# --------------------------------------------------

PrecisionRecallDisplay.from_predictions(
    yte,
    prob,
)

plt.title("Churn Prediction - Precision Recall Curve")

plt.savefig(
    os.path.join(REPORT_DIR, "pr_curve.png"),
    bbox_inches="tight",
)

plt.close()


# --------------------------------------------------
# 12. SHAP FEATURE IMPORTANCE
# --------------------------------------------------

print("\nGenerating SHAP explanation...")

prep = pipe.named_steps["prep"]

background = prep.transform(
    Xtr.sample(
        min(200, len(Xtr)),
        random_state=RANDOM_STATE,
    )
)

sample = prep.transform(
    Xte.sample(
        min(300, len(Xte)),
        random_state=RANDOM_STATE,
    )
)

model = pipe.named_steps["model"]

shap_explainer = explainer(
    model,
    background,
)

values = np.asarray(
    shap_explainer.shap_values(sample)
)

if values.ndim == 3:
    values = values[:, :, 1]

shap.summary_plot(
    values,
    sample,
    feature_names=prep.get_feature_names_out(),
    show=False,
)

plt.savefig(
    os.path.join(REPORT_DIR, "shap_summary.png"),
    bbox_inches="tight",
)

plt.close()


# --------------------------------------------------
# 13. SAVE FINAL MODEL
# --------------------------------------------------

print("\nSaving trained model...")

joblib.dump(
    {
        "pipeline": pipe,
        "threshold": threshold,
        "background": background,
    },
    MODEL_PATH,
)

print("\n===================================")
print("MODEL TRAINING COMPLETED SUCCESSFULLY")
print("===================================")

print("Saved model:", MODEL_PATH)
print("Reports directory:", REPORT_DIR)
