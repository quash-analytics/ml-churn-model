# Churn Model Training Steps

Model: XGBoost
Data: `new_churn_data.csv`

## 1. Data Understanding & Cleaning
- Check for missing values, duplicates, data types
- Fix `TotalCharges` (likely stored as string with blank entries for tenure=0)
- Check class balance on `Churn` (telco churn is usually ~25-30% positive — moderate imbalance)

## 2. Train/Test Split
- Split *before* any preprocessing to avoid leakage
- Stratify on `Churn` to preserve class ratio
- Hold out ~20% for test; consider a separate validation set or just use CV

## 3. Feature Engineering
- Encode categoricals: XGBoost can handle this via one-hot or native categorical support (`enable_categorical=True`)
- Drop `customerID` (identifier, not predictive)
- Consider derived features: tenure buckets, charges-per-tenure ratio, count of add-on services
- Decide what to do with `TotalCharges` vs `MonthlyCharges` × `tenure` (likely collinear)

## 4. Handle Class Imbalance
- Use `scale_pos_weight` in XGBoost (ratio of negative/positive class)
- Alternative: SMOTE, but scale_pos_weight is usually cleaner for XGBoost

## 5. Baseline Model
- Train a simple logistic regression first as a sanity-check baseline
- Gives you a floor to beat and catches obvious bugs early

## 6. Train XGBoost
- Start with reasonable defaults (max_depth=4-6, learning_rate=0.05-0.1, n_estimators=200-500)
- Use early stopping on a validation set

## 7. Hyperparameter Tuning
- Grid/random search or Optuna over max_depth, learning_rate, n_estimators, subsample, colsample_bytree, min_child_weight
- Tune on CV, not the test set

## 8. Evaluation
- Don't rely on accuracy alone (imbalanced classes) — use precision, recall, F1, ROC-AUC, PR-AUC
- Confusion matrix to understand FP/FN tradeoff (in churn, FN — missing a churner — is usually costlier)
- Calibration check if you'll use predicted probabilities for prioritization

## 9. Interpretability
- SHAP values for feature importance and individual predictions
- Useful for stakeholder buy-in and identifying actionable churn drivers

## 10. Threshold Selection
- Default 0.5 threshold is rarely right for imbalanced problems
- Pick threshold based on business cost of FP vs FN (e.g. cost of retention offer vs cost of losing customer)

## 11. Productionize
- Save model (pickle, or `model.save_model()` for XGBoost's native format — more stable across versions)
- Build a scoring pipeline that matches training preprocessing exactly
- Plan for monitoring/retraining cadence as customer behavior drifts