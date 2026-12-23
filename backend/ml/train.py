import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold, cross_validate,
                                     cross_val_predict, train_test_split)
from xgboost import XGBClassifier
from .pipeline import build, clean
from .predict import explainer

COST_MISS, COST_OFFER = 500, 50  # assumed business costs: change and justify these

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
X, y = clean(df), (df["Churn"] == "Yes").astype(int)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42)

def models(weighted=False):
    w = "balanced" if weighted else None
    ratio = (ytr == 0).sum() / (ytr == 1).sum() if weighted else 1
    return {"logistic": LogisticRegression(max_iter=2000, class_weight=w),
            "forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight=w, random_state=42),
            "xgboost": XGBClassifier(max_depth=3, learning_rate=0.05, scale_pos_weight=ratio, random_state=42)}

rows = []
for strategy in ["none", "class_weight", "smote"]:
    for name, m in models(strategy == "class_weight").items():
        pipe = build(m, SMOTE(random_state=42) if strategy == "smote" else None)
        s = cross_validate(pipe, Xtr, ytr, cv=cv, scoring=["precision", "recall", "f1", "roc_auc"])
        rows.append({"model": name, "imbalance": strategy,
                     **{k[5:]: v.mean() for k, v in s.items() if k.startswith("test_")}})
table = pd.DataFrame(rows).round(3)
table.to_csv("reports/comparison.csv", index=False)
print(table.to_string(index=False))

# Tune without resampling so probabilities stay realistic; the threshold handles imbalance.
best = table[table.imbalance == "none"].sort_values("roc_auc").iloc[-1]["model"]
grids = {"logistic": {"model__C": [0.01, 0.1, 0.3, 1, 3, 10]},
         "forest": {"model__max_depth": [4, 8, 12, None], "model__min_samples_leaf": [1, 5, 20]},
         "xgboost": {"model__max_depth": [2, 3, 5], "model__learning_rate": [0.01, 0.05, 0.1],
                     "model__n_estimators": [100, 300, 500]}}
search = RandomizedSearchCV(build(models()[best]), grids[best], n_iter=6, cv=cv,
                            scoring="roc_auc", random_state=42).fit(Xtr, ytr)
pipe = search.best_estimator_

# Threshold comes from out-of-fold training predictions, never from the test set.
oof = cross_val_predict(pipe, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
cost = lambda t: COST_MISS * ((oof < t) & (ytr == 1)).sum() + COST_OFFER * (oof >= t).sum()
threshold = float(min(np.arange(0.05, 0.95, 0.01), key=cost))

prob = pipe.predict_proba(Xte)[:, 1]
pred = (prob >= threshold).astype(int)
print(f"\nBest: {best} | threshold {threshold:.2f} | TEST precision {precision_score(yte, pred):.3f} "
      f"recall {recall_score(yte, pred):.3f} f1 {f1_score(yte, pred):.3f} auc {roc_auc_score(yte, prob):.3f}")
ConfusionMatrixDisplay.from_predictions(yte, pred); plt.savefig("reports/confusion.png"); plt.close()
PrecisionRecallDisplay.from_predictions(yte, prob); plt.savefig("reports/pr_curve.png"); plt.close()

prep = pipe.named_steps["prep"]
background = prep.transform(Xtr.sample(200, random_state=42))
sample = prep.transform(Xte.sample(300, random_state=42))
values = np.asarray(explainer(pipe.named_steps["model"], background).shap_values(sample))
if values.ndim == 3:
    values = values[:, :, 1]
shap.summary_plot(values, sample, feature_names=prep.get_feature_names_out(), show=False)
plt.savefig("reports/shap_summary.png", bbox_inches="tight")
joblib.dump({"pipeline": pipe, "threshold": threshold, "background": background}, "models/churn.joblib")
