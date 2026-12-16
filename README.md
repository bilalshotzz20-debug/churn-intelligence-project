# Churn Prediction & Retention Intelligence System

End-to-end data analyst project: **Bronze -> Silver -> Gold** data pipeline, exploratory analysis, Logistic Regression + SMOTE modeling, SHAP explainability, dollar-quantified ROI, and an interactive Streamlit dashboard.

---

## Business Problem
A subscription telecom company faces **26.54% annual churn**. Goal: identify high-risk customers, explain *why* they churn, and quantify the ROI of targeted retention campaigns.

---

## Key Results
- **Champion model:** Logistic Regression (`StandardScaler -> SMOTE -> LR`)
- **Test set (n=1,409):** ROC-AUC **0.8446**, PR-AUC **0.6625**, Recall **78.3%**, Precision **50.9%**
- **5-fold stratified CV:** ROC-AUC **0.847 +/- 0.010**, PR-AUC **0.668 +/- 0.015**
- **Business impact:** **$1,248,599 net benefit**, **1,679.6% ROI**, **$3,235,561 ARR protected**

---

## Project Architecture
