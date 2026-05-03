# Loan Default Prediction

## Problem Statement
Predict whether a customer will default on a loan based on financial and behavioral features. This helps financial institutions reduce risk and make better lending decisions.

## Dataset
Used the Give Me Some Credit dataset from Kaggle.

## Project Workflow
- Performed Exploratory Data Analysis (EDA)
- Handled missing values using median imputation
- Created new features: 
   - Debt-to-income ratio
   - Income per dependent
- Addressed class imbalance using SMOTE
- Applied StandardScaler for Logistic Regression
- Trained models:
   - Logistic Regression
   - Random Forest
- Evaluated using:
   - Precision, Recall, F1-score
   - ROC-AUC
   - Confusion Matrix

## Model Performance

| Model                          | Recall   | Precision   | ROC-AUC Score |
|--------------------------------|----------|-------------|---------------|
|Logistic Regression             | 0.63     | 0.12        | 0.71          |
|Random Forest                   | 0.57     | 0.23        | 0.81          |
|Random Forest (Threshold=0.3)   | 0.79     | 0.16        | 0.81          |

## Threshold Tuning
- Default threshold (0.5) → Recall ≈ 57%
- Tuned threshold (0.3) → Recall ≈ 79%

Reduced false negatives significantly (fewer missed defaulters)

## Confusion Matrix Insights
- After threshold tuning:
    - False negatives decreased
    - True positives increased
    - False positives increased (acceptable trade-off)

Focus was on minimizing missed defaulters

## Feature Importance Insights
Key factors influencing loan default:
  - High credit utilization → higher risk
  - High debt ratio → financial stress
  - Lower income → higher default probability
  - Past late payments → strong predicto

## Model Saving
- Saved trained model using **joblib**
- Stored decision threshold separately using JSON

```python
import joblib
import json

joblib.dump(rf_model, "loan_default_rf_model.pkl")

json.dump({"threshold": 0.3}, open("model_config.json", "w"))

```
## Conclusiom
- Random Forest achieved ROC-AUC ≈ 0.81
- Threshold tuning improved recall significantly
- Model effectively identifies high-risk borrowers
