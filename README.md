# Telecom Customer Churn — ML Model API

Predicts whether a telecom customer is likely to churn, served as a containerised REST API.

## Project Structure

```
ml-churn-model/
├── app/
│   ├── main.py                          # FastAPI app
│   └── model/
│       └── churn_model/
│           ├── churn_model.ipynb        # Full ML pipeline notebook
│           ├── churn_model.pkl          # Serialised model bundle
│           └── new_churn_data.csv       # Training data
├── Dockerfile
├── requirements.txt
└── README.md
```

## Model Overview

| Detail | Value |
|---|---|
| Algorithm | XGBoost (tuned via Optuna) |
| Training metric | AUC-PR |
| Class imbalance handling | `scale_pos_weight` |
| Threshold | Optimised for F1 (stored in pickle) |
| Interpretability | SHAP TreeExplainer |

The full pipeline — EDA, feature engineering, preprocessing, training, evaluation, SHAP analysis, and hyperparameter tuning — is documented in `churn_model.ipynb`.

## Running Locally

```bash
uvicorn app.main:app --reload
```

API available at `http://localhost:8000`
Swagger UI at `http://localhost:8000/docs`

## Running with Docker

```bash
docker build -t churn-model .
docker run -p 8000:8000 churn-model
```

## API Endpoints

### `GET /`
Health check.
```json
{"health_check": "OK", "model": "churn_xgboost_tuned", "threshold": 0.42}
```

### `POST /predict`
Returns a churn prediction for a single customer.

**Request body:**
```json
{
  "tenure": 24,
  "MonthlyCharges": 72.50,
  "TotalCharges": 1740.00,
  "gender": "Male",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "charges_per_tenure": 2.90,
  "addon_count": 2,
  "charges_gap": 0.0
}
```

> **Note on engineered features:**
> - `charges_per_tenure` = `MonthlyCharges / (tenure + 1)`
> - `addon_count` = count of add-on services (OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies) set to `"Yes"`
> - `charges_gap` = `TotalCharges - (MonthlyCharges * tenure)`

**Response:**
```json
{
  "churn": true,
  "churn_probability": 0.6647
}
```

## Dependencies

See `requirements.txt`. Key packages:

- `fastapi` + `uvicorn` — API serving
- `xgboost` — model
- `scikit-learn` — preprocessing pipeline
- `shap` — model interpretability
- `optuna` — hyperparameter tuning
