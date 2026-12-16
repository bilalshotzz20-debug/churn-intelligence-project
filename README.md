# 📉 Churn Prediction & Retention Intelligence System

> End-to-end data analyst project: **Bronze → Silver → Gold** pipeline, EDA, Logistic Regression + SMOTE modeling, SHAP explainability, dollar-quantified ROI, and an interactive Streamlit dashboard.

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-red)](https://shap.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B)](https://streamlit.io/)

---

## 🎯 Results at a Glance

| Metric | Value |
|---|---|
| **Champion model** | Logistic Regression (StandardScaler → SMOTE → LR) |
| **ROC-AUC (test)** | **0.8446** |
| **PR-AUC (test)** | **0.6625** |
| **Recall (churners caught)** | **78.3%** (293 of 374) |
| **Precision** | **50.9%** (1.92× lift over base rate) |
| **5-fold CV ROC-AUC** | 0.847 ± 0.010 |
| **Net retention benefit** | **USD 1,248,599** |
| **Campaign ROI** | **1,679.6%** |
| **ARR protected** | **USD 3,235,561** |

---

## 💼 Business Problem

A subscription telecom company faces **26.54% annual churn**. The leadership team needs to know:

1. **Who** is at risk of churning?
2. **Why** are they leaving?
3. **Which** retention actions are worth the investment?

This project builds a predictive system that answers all three — and quantifies the dollar value of acting on it.

---

## 🧩 Project Architecture

churn-intelligence-project/
├── data/
│ ├── telco_churn.csv raw source (7,043 × 21)
│ ├── bronze_telco.parquet raw audit snapshot
│ ├── silver_telco_clean.parquet cleaned
│ ├── gold_telco_features.parquet engineered + one-hot
│ └── scored_customers.parquet + probabilities, risk tiers, revenue at risk
├── notebooks/
│ └── 01_end_to_end_analysis.ipynb full reproducible analysis
├── models/
│ ├── champion_pipeline.joblib scaler → SMOTE → LR
│ ├── feature_columns.joblib
│ ├── scaler.joblib
│ ├── lr_classifier.joblib
│ └── shap_background.joblib
├── app/
│ └── streamlit_app.py 3-page interactive dashboard
├── reports/
│ ├── business_memo.md executive recommendation memo
│ └── chart_01 … chart_12.png saved analysis visuals
├── requirements.txt
└── README.md


### Layered Data Pipeline (Bronze → Silver → Gold)

| Layer | File | Shape | Purpose |
|---|---|---|---|
| 🥉 **Bronze** | `bronze_telco.parquet` | 7,043 × 21 | Raw, unmodified — audit snapshot |
| 🥈 **Silver** | `silver_telco_clean.parquet` | 7,043 × 20 | Cleaned, business rules applied |
| 🥇 **Gold** | `gold_telco_features.parquet` | 7,043 × 39 | Engineered features + one-hot, model-ready |
| 📊 **Scored** | `scored_customers.parquet` | 7,043 × 43 | Probabilities, risk tiers, revenue at risk |

---

## 🔍 Key Findings

### Four churn magnets (all confirmed in EDA)

| Driver | Highest-risk segment | Churn rate | Share of all churners |
|---|---|---|---|
| **Contract** | Month-to-month | **42.71%** | **88.6%** |
| **Payment method** | Electronic check | **45.29%** | **57.3%** |
| **Internet service** | Fiber optic | **41.89%** | **69.4%** |
| **Tenure** | 0–12 months | **47.44%** | **55.5%** |

- Month-to-month customers churn **15× more** than two-year customers (42.71% vs 2.83%).
- Fiber optic is the premium product — yet it drives **69.4%** of all churn.
- First-year customers account for **55.5%** of churners — onboarding is the critical window.

### 🧠 Simpson's Paradox — detected and resolved

The naive engineered feature `addon_count = 0` showed **21.41%** churn — misleading.
It blended two very different groups:

- Phone-only customers (no internet): **7.40%** churn
- Internet customers with zero add-ons: **52.24%** churn

Adding a `has_internet` interaction and creating `internet_addon_count` revealed a clean monotonic staircase:

| Internet add-ons | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| **Churn rate** | **52.24%** | 45.76% | 35.82% | 27.37% | 22.30% | 12.43% | **5.28%** |

---

## 🛠️ Feature Engineering

| Feature | Formula | Validated signal |
|---|---|---|
| `tenure_bucket` | 0–12 / 13–24 / 25–48 / 49–72 mo | First-year churn 47.4% vs 9.5% at 49–72 mo |
| `avg_monthly_charge` | `TotalCharges / tenure` (or `MonthlyCharges` if tenure = 0) | Normalized lifetime spend |
| `addon_count` | Count of "Yes" across 6 add-on services | Confounded by phone-only customers |
| `charge_to_tenure_ratio` | `MonthlyCharges / (tenure + 1)` | Loyalty proxy |
| `has_internet` | `InternetService != "No"` | Separates phone-only (7.40% churn) |
| `internet_addon_count` | `addon_count × has_internet` | **52.24% → 5.28% monotonic decline** |

---

## 🤖 Modeling

### Model comparison — held-out test set (n = 1,409)

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **Logistic Regression** 🏆 | **0.8446** | **0.6625** | 0.5087 | **0.7834** | **0.6168** |
| XGBoost | 0.8408 | 0.6525 | 0.5842 | 0.6310 | 0.6067 |
| LightGBM | 0.8330 | 0.6294 | 0.5934 | 0.5775 | 0.5854 |
| Random Forest | 0.8282 | 0.6155 | 0.5641 | 0.5882 | 0.5759 |

### Why Logistic Regression won

- Churn drivers are largely **monotonic and additive**
- **SMOTE** interpolation favors linear decision boundaries
- Best **PR-AUC, ROC-AUC, and recall** — and ~4× faster, fully interpretable
- **Zero data leakage:** `SMOTE` lives inside an `imblearn.Pipeline` (training folds only)

### Cross-validation stability

| Metric | Mean | Std |
|---|---|---|
| ROC-AUC | 0.8471 | 0.0098 |
| PR-AUC | 0.6680 | 0.0148 |
| Recall | 0.7919 | 0.0136 |
| Precision | 0.5261 | 0.0106 |
| F1 | 0.6321 | 0.0096 |

---

## 🔎 Explainability (SHAP)

- **Global:** beeswarm + mean-|SHAP| bar — tenure, monthly charges, fiber optic, two-year contract are the top drivers
- **Local:** per-customer waterfall — e.g. highest-risk customer (predicted churn 98.4%, actual: churned) flagged by extreme `charge_to_tenure_ratio`, 1-month tenure, fiber optic service, and no long-term contract
- **Multicollinearity noted:** spend features (`TotalCharges`, `MonthlyCharges`, ratio features) are algebraically related — individual SHAP contributions can offset, while net predictions stay accurate

![SHAP Beeswarm](reports/chart_09_shap_beeswarm.png)

---

## 💰 Business Impact

### Risk tier segmentation

| Tier | Customers | Avg Pred Prob | Actual Churn Rate | Expected Revenue at Risk |
|---|---|---|---|---|
| Low (< 0.35) | 3,326 | 12.0% | 6.0% | USD 306,272 |
| Medium (0.35–0.60) | 1,424 | 47.0% | 25.0% | USD 517,595 |
| High (≥ 0.60) | 2,293 | 78.0% | 58.0% | **USD 1,687,303** |

- Risk tiers are **monotonically separated** — actual churn 6% → 25% → 58%
- High-risk customers (32.6% of base) hold **67.2%** of all expected revenue at risk

### Retention campaign ROI (threshold ≥ 0.35)

| Metric | Value |
|---|---|
| Customers targeted | **3,717** |
| Offer cost (USD 20 each) | USD 74,340 |
| Expected LTV saved (24 months) | USD 1,322,939 |
| **Net expected benefit** | **USD 1,248,599** |
| **ROI** | **1,679.6%** |
| **ARR protected** | **USD 3,235,561** |

> **Note on calibration:** SMOTE inflates predicted probabilities (High tier avg 78% vs actual 58%) because training balanced the classes. Ranking remains valid for threshold-based targeting; production calibration (Platt scaling / isotonic) is recommended for exact expected-value budgeting.

---

## 📱 Interactive Dashboard

The Streamlit app has three pages:

1. **Executive Summary** — KPIs, risk tier table, ROI cards, risk-tier chart
2. **Customer Explorer** — filter by risk tier, top-50 table, per-customer SHAP explanation
3. **Model Performance & Insights** — model comparison, CV stability, saved analysis charts

### Run it locally

```bash
streamlit run app/streamlit_app.py

# 1. Enter the project
D:
cd D:\projects\churn-intelligence-project

# 2. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Open the analysis notebook
jupyter notebook notebooks\01_end_to_end_analysis.ipynb

# 5. Launch the dashboard
streamlit run app\streamlit_app.py

🧠 Skills Demonstrated
Skill	Where it shows
Data warehousing layers	Bronze / Silver / Gold parquet pipeline
Data quality auditing	11 blank TotalCharges found; business-correct 0 fill
Feature engineering	tenure buckets, charge ratios, add-on interactions
Statistical thinking	Simpson's paradox detected and resolved
Imbalanced ML	SMOTE inside imblearn.Pipeline, PR-AUC evaluation
Model comparison	LR vs RF vs XGBoost vs LightGBM with 5-fold CV
Explainable AI	SHAP global + local explanations
Business analysis	Risk tiers, revenue at risk, ROI quantification
Dashboarding	3-page Streamlit app
Reproducibility	Layered parquet snapshots, saved model artifacts, Git

⚠️ Limitations & Next Steps
Dataset is cross-sectional — add monthly usage logs and support-ticket history for stronger features

Multicollinearity among spend features — production fix: drop redundant ratios or use L1 regularization

SMOTE inflates predicted probabilities — add Platt scaling / isotonic calibration

Retention success rate (30%) and offer cost (USD 20) are assumptions — calibrate with A/B test data

📄 Documentation
reports/business_memo.md — executive recommendation memo

notebooks/01_end_to_end_analysis.ipynb — full reproducible analysis

👤 Author
Bilal — GitHub: @bilalshotzz20-debug

⭐ If you find this project useful, feel free to star the repo.

text

---

## 🚀 Save & Push

**Option A — from VS Code / Notepad:**
1. Open `D:\projects\churn-intelligence-project\README.md`
2. Select all (`Ctrl + A`) → paste the block above → save (`Ctrl + S`)

**Option B — from a notebook cell (one shot):**

```python
# Cell — overwrite README.md
readme = r"""
# 📉 Churn Prediction & Retention Intelligence System
...paste the same content here...
"""
with open(r"D:\projects\churn-intelligence-project\README.md", "w", encoding="utf-8") as f:
    f.write(readme)
print("✅ README.md updated")
