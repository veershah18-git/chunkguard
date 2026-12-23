# ChurnGuard
Predicts telecom customer churn and explains each prediction with SHAP.

## Problem
Churn means a customer leaving. Keeping a customer is usually cheaper than winning a new one, so we flag risky customers early.

## Architecture
CSV -> cleaning -> pipeline (preprocess + model) -> churn.joblib -> FastAPI -> React

## Setup (Python 3.11, Node 20+)
1. Download "Telco Customer Churn" from https://www.kaggle.com/datasets/blastchar/telco-customer-churn
   and put `WA_Fn-UseC_-Telco-Customer-Churn.csv` in `backend/data/`.
2. Backend (from `backend/`):

        python -m venv .venv
        .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
        pip install -r requirements.txt
        python -m ml.eda
        python -m ml.train
        python -m pytest
        uvicorn app.main:app --reload

3. Frontend (second terminal, from `frontend/`): `npm install` then `npm run dev`, open http://localhost:5173

Docker (after training): `docker build -t churnguard backend` then `docker run -p 8000:8000 churnguard`

## Results
Paste `backend/reports/comparison.csv` and the TEST line from training here.

## Design notes
- Leakage: preprocessing and SMOTE are fitted only on training folds; the test set is used once.
- Accuracy misleads: only about a quarter of customers churn, so "nobody leaves" scores about 73%.
- ROC-AUC measures ranking across all thresholds; the precision-recall curve focuses on churners.
- Imbalance: class weights and SMOTE are compared; the final model uses a cost-based threshold instead.
- SHAP splits one prediction into a contribution per feature. It explains the model, not real-world cause.
- Costs (500 per missed churner, 50 per offer) are assumptions.

## Screenshots
Add yours here.
