# ibm-hr-attrition-analytics
# IBM HR Analytics — Employee Attrition Prediction & Clustering

End-to-end data mining and machine learning workflow on the **IBM HR Analytics Employee Attrition & Performance** dataset (1,470 records, 51 post-encoding features, 16.12% attrition rate).

## Dataset Source
* **Kaggle:** https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

## Repository Contents
* `Untitled4.ipynb` — Executed Google Colab notebook (EDA, leakage-safe preprocessing comparisons, K-Means clustering with $k=3$, `GridSearchCV` tuning, confusion matrices, and feature importances).
* `untitled4.py` — Python script export of the analysis pipeline.

## Key Results (Test Set)
* **Selected Best Model:** **Random Forest (Tuned)** — F1-score: **0.4646**, Recall: **0.4894**, Precision: **0.4423**, Accuracy: **0.8197**.
* **Baseline Comparison:** **Logistic Regression (Tuned)** — F1-score: **0.4324**, Recall: **0.3404**, Precision: **0.5926**, Accuracy: **0.8571**.
* **Top Drivers:** `MonthlyIncome`, `TotalWorkingYears`, `OverTime`, `Age`, and `YearsAtCompany`.
