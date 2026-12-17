📉 Churn Prediction & Retention Intelligence System

Turning Customer Data into Predictive Insights and Profitable Retention Strategies

An end-to-end Data Analytics, Machine Learning, and Business Intelligence project that identifies customers at risk of leaving, explains the factors driving churn, and estimates the financial impact of proactive retention strategies.

Built using Python, SQL-style data engineering principles, Scikit-learn, SMOTE, SHAP, and Streamlit.

"Python" (https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
"Scikit-learn" (https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn&logoColor=white)
"SHAP" (https://img.shields.io/badge/SHAP-Explainable%20AI-red)
"Streamlit" (https://img.shields.io/badge/Streamlit-Interactive%20Dashboard-FF4B4B?logo=streamlit&logoColor=white)
"Pandas" (https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
"Status" (https://img.shields.io/badge/Project-Completed-success)

---

🎯 Project Overview

Customer churn is one of the most important challenges facing subscription-based businesses. Losing customers directly affects recurring revenue, customer lifetime value, and long-term business growth.

This project develops a complete Churn Prediction & Retention Intelligence System using the Telco Customer Churn dataset.

The system transforms raw customer data into actionable business intelligence through a structured Bronze → Silver → Gold data pipeline, exploratory data analysis, predictive modeling, explainable AI, financial impact estimation, and an interactive Streamlit dashboard.

Key Results

Performance Indicator| Result
Dataset Size| 7,043 Customers
Champion Model| Logistic Regression
Test ROC-AUC| 0.8446
Test PR-AUC| 0.6625
Churn Recall| 78.34%
Churn Precision| 50.87%
5-Fold CV ROC-AUC| 0.8471 ± 0.0098
Estimated Net Retention Benefit| $1,248,599
Estimated Campaign ROI| 1,679.6%
Estimated ARR Protected| $3,235,561

Financial figures are scenario-based estimates using explicit retention and campaign-cost assumptions, not realized business outcomes.

---

💼 Business Problem

The telecom dataset contains a customer churn rate of approximately 26.54%.

The business needs a reliable way to identify customers who may leave and determine where retention investments can deliver the greatest value.

This project addresses three essential business questions:

1. Who is likely to churn?
   Identify customers with elevated churn probabilities and segment them into actionable risk tiers.

2. Why are customers leaving?
   Discover churn patterns through exploratory analysis, feature engineering, and SHAP explainability.

3. How can the business reduce financial losses?
   Prioritize retention campaigns and estimate potential revenue protection, campaign costs, and return on investment.

Business Objective

Build a predictive intelligence system that connects customer behavior, machine learning predictions, and financial decision-making.

---

🏗️ Project Architecture

The project follows a structured, reproducible data workflow.

churn-intelligence-project/
│
├── data/
│   ├── telco_churn.csv
│   ├── bronze_telco.parquet
│   ├── silver_telco_clean.parquet
│   ├── gold_telco_features.parquet
│   └── scored_customers.parquet
│
├── notebooks/
│   └── 01_end_to_end_analysis.ipynb
│
├── models/
│   ├── champion_pipeline.joblib
│   ├── feature_columns.joblib
│   ├── scaler.joblib
│   ├── lr_classifier.joblib
│   └── shap_background.joblib
│
├── app/
│   └── streamlit_app.py
│
├── reports/
│   ├── business_memo.md
│   ├── chart_01.png
│   ├── chart_02.png
│   └── ...
│
├── requirements.txt
└── README.md

Bronze → Silver → Gold Data Pipeline

A layered data engineering approach separates raw data, cleaned records, engineered features, and model predictions.

Layer| Dataset| Dimensions| Purpose
🥉 Bronze| "bronze_telco.parquet"| 7,043 × 21| Original raw-data snapshot
🥈 Silver| "silver_telco_clean.parquet"| 7,043 × 20| Cleaned and validated data
🥇 Gold| "gold_telco_features.parquet"| 7,043 × 39| Engineered, model-ready features
📊 Scored| "scored_customers.parquet"| 7,043 × 43| Predictions, risk tiers, and revenue-at-risk estimates

Each layer preserves a clear separation between data preparation, analytical transformation, and business consumption.

---

🔍 Exploratory Data Analysis & Key Findings

The exploratory analysis identified four major churn drivers.

1. Contract Type

Customer Segment| Churn Rate
Month-to-month| 42.71%
Two-year contract| 2.83%

Month-to-month customers represent 88.6% of all churners.

Customers without long-term commitments demonstrate substantially higher churn risk.

2. Payment Method

Payment Method| Churn Rate
Electronic check| 45.29%

Electronic-check customers account for 57.3% of all churners.

3. Internet Service

Customer Segment| Churn Rate
Fiber optic| 41.89%

Fiber-optic customers represent 69.4% of all churners, highlighting an important opportunity to investigate service quality, pricing, and customer satisfaction.

4. Customer Tenure

Customer Tenure| Churn Rate
0–12 months| 47.44%
49–72 months| 9.50%

First-year customers account for 55.5% of all churners.

This makes early customer onboarding and engagement important retention priorities.

---

🧠 Statistical Insight: Simpson's Paradox

One of the most interesting discoveries involved the engineered feature "addon_count".

Initially, customers with zero add-ons appeared to have a churn rate of only 21.41%.

However, this result combined two fundamentally different customer groups:

Customer Segment| Churn Rate
Phone-only customers without internet| 7.40%
Internet customers without add-ons| 52.24%

The aggregated feature concealed an important relationship.

To resolve this issue, the analysis introduced:

- "has_internet"
- "internet_addon_count"

The resulting analysis revealed a clear decreasing churn pattern as internet add-on adoption increased.

Internet Add-ons| Churn Rate
0| 52.24%
1| 45.76%
2| 35.82%
3| 27.37%
4| 22.30%
5| 12.43%
6| 5.28%

Business Insight: Internet customers without additional services represent a particularly vulnerable segment and may benefit from targeted engagement and relevant service bundles.

---

⚙️ Feature Engineering

Feature engineering transformed the original customer records into more informative predictive variables.

Feature| Engineering Logic| Analytical Purpose
"tenure_bucket"| Groups customers by tenure| Identifies early-life churn patterns
"avg_monthly_charge"| TotalCharges / tenure, with MonthlyCharges used when tenure = 0| Normalizes customer spending
"addon_count"| Counts subscribed add-on services| Measures service adoption
"charge_to_tenure_ratio"| MonthlyCharges / (tenure + 1)| Captures a charge-to-tenure relationship
"has_internet"| InternetService != No| Separates internet and phone-only customers
"internet_addon_count"| addon_count × has_internet| Measures internet add-on adoption

The engineered features were evaluated through exploratory analysis to understand their relationships with customer churn.

---

🤖 Machine Learning & Model Development

Modeling Strategy

The project uses a supervised binary classification approach to predict whether a customer is likely to churn.

Because the dataset contains imbalanced target classes, the modeling workflow incorporates SMOTE to improve minority-class learning.

Champion Model

Logistic Regression with StandardScaler and SMOTE

The training workflow uses an imbalanced-learn pipeline:

Input Features
      |
      v
StandardScaler
      |
      v
SMOTE
      |
      v
Logistic Regression
      |
      v
Churn Probability

SMOTE is applied within the training pipeline rather than before the train-test split, preventing synthetic oversampling from contaminating the held-out test set.

Model Comparison

Held-out test set: 1,409 customers

Model| ROC-AUC| PR-AUC| Precision| Recall| F1
Logistic Regression 🏆| 0.8446| 0.6625| 0.5087| 0.7834| 0.6168
XGBoost| 0.8408| 0.6525| 0.5842| 0.6310| 0.6067
LightGBM| 0.8330| 0.6294| 0.5934| 0.5775| 0.5854
Random Forest| 0.8282| 0.6155| 0.5641| 0.5882| 0.5759

Why Logistic Regression Was Selected

Logistic Regression achieved the strongest overall ROC-AUC, PR-AUC, recall, and F1-score among the evaluated models.

Additional advantages include:

- Strong performance on the imbalanced classification problem.
- High churn detection capability.
- Interpretable model behavior.
- Computational efficiency.
- Compatibility with SHAP-based explanations.
- A reproducible training pipeline.

The champion model prioritizes detecting potential churners while maintaining a useful balance between precision and recall.

Cross-Validation Stability

Five-fold cross-validation was used to evaluate model consistency.

Metric| Mean| Standard Deviation
ROC-AUC| 0.8471| 0.0098
PR-AUC| 0.6680| 0.0148
Recall| 0.7919| 0.0136
Precision| 0.5261| 0.0106
F1-score| 0.6321| 0.0096

The relatively low standard deviations indicate consistent performance across the evaluated folds.

---

🔎 Explainable AI: SHAP Analysis

Predictive performance alone is insufficient for business decision-making.

The project integrates SHAP (SHapley Additive exPlanations) to explain model behavior at both global and individual customer levels.

Global Explainability

SHAP analysis identifies the features that contribute most strongly to model predictions.

Major drivers include:

- Customer tenure.
- Monthly charges.
- Fiber-optic internet service.
- Contract type.
- Customer spending patterns.

Local Explainability

Individual SHAP waterfall explanations demonstrate why a particular customer receives a high or low churn prediction.

For example, one high-risk customer received a predicted churn probability of 98.4%.

Important contributing factors included:

- One-month customer tenure.
- Fiber-optic internet service.
- Absence of a long-term contract.
- A high charge-to-tenure ratio.

The customer's actual outcome was also churn.

Important Modeling Consideration

Several spending-related variables are mathematically or statistically related, including "TotalCharges", "MonthlyCharges", and derived charge ratios.

This multicollinearity can influence how individual SHAP contributions are distributed.

Consequently, individual feature contributions should be interpreted alongside the overall model prediction.

SHAP Visualization

"SHAP Beeswarm Analysis" (reports/chart_09_shap_beeswarm.png)

---

💰 Business Intelligence & Financial Impact

The predictive model converts customer-level churn probabilities into actionable risk segments.

Customer Risk Segmentation

Three risk categories were established using predicted churn probabilities.

Risk Tier| Customers| Average Predicted Risk| Actual Churn Rate| Revenue at Risk
Low (< 0.35)| 3,326| 12.0%| 6.0%| $306,272
Medium (0.35–0.60)| 1,424| 47.0%| 25.0%| $517,595
High (≥ 0.60)| 2,293| 78.0%| 58.0%| $1,687,303

Key Business Insights

- Risk tiers demonstrate increasing actual churn rates: 6%, 25%, and 58%.
- High-risk customers represent approximately 32.6% of the customer base.
- This segment accounts for approximately 67.2% of the estimated revenue at risk.

Business Recommendation: Prioritize high-risk customers for retention campaigns while designing lower-cost engagement strategies for medium-risk customers.

Retention Campaign Simulation

The project includes a scenario-based financial model using the following assumptions:

- Retention campaign threshold: predicted churn probability ≥ 0.35.
- Targeted customers: 3,717.
- Retention offer cost: $20 per customer.
- Assumed retention success rate: 30%.
- Customer lifetime value horizon: 24 months.

Estimated Financial Results

Financial Metric| Estimated Value
Customers Targeted| 3,717
Total Campaign Cost| $74,340
Expected LTV Saved| $1,322,939
Net Retention Benefit| $1,248,599
Campaign ROI| 1,679.6%
Estimated ARR Protected| $3,235,561

ROI Calculation

[
ROI = \frac{Net\ Benefit}{Campaign\ Cost}\times100
]

[
ROI = \frac{1,248,599}{74,340}\times100
]

[
\boxed{ROI = 1,679.6%}
]

These figures represent a modeled business scenario, not verified savings or realized retention performance.

Probability Calibration Consideration

SMOTE changes the class distribution during model training, which can affect the calibration of predicted probabilities.

The high-risk tier demonstrates this difference:

- Average predicted churn probability: 78%.
- Actual observed churn rate: 58%.

The model remains useful for ranking customers, but production financial decisions should incorporate probability calibration.

Recommended approaches:

- Platt Scaling.
- Isotonic Regression.
- Calibration curves.
- A/B testing of retention campaigns.

---

📊 Interactive Streamlit Dashboard

The project includes a three-page interactive dashboard designed to make predictive insights accessible to business stakeholders.

1. Executive Summary

- Overall customer and churn KPIs.
- Customer risk distribution.
- Revenue-at-risk analysis.
- Retention campaign ROI.
- Executive-level business insights.

2. Customer Explorer

- Interactive risk-tier filtering.
- Top-50 customer risk table.
- Individual customer churn probabilities.
- Customer-level SHAP explanations.
- Identification of high-priority retention opportunities.

3. Model Performance & Insights

- Machine learning model comparison.
- Cross-validation performance.
- Evaluation metrics.
- Exploratory analysis visualizations.
- SHAP explainability charts.

Launch the Dashboard

streamlit run app/streamlit_app.py

---

🛠️ Technology Stack

Category| Technologies
Programming| Python 3.11
Data Manipulation| Pandas, NumPy
Data Storage| Parquet, PyArrow
Visualization| Matplotlib, Seaborn
Statistical Analysis| Exploratory Data Analysis
Machine Learning| Scikit-learn
Imbalanced Learning| Imbalanced-learn, SMOTE
Gradient Boosting| XGBoost, LightGBM
Explainable AI| SHAP
Interactive Dashboard| Streamlit
Model Persistence| Joblib
Development| Jupyter Notebook, VS Code
Version Control| Git, GitHub

---

🚀 Installation & Setup

Follow these steps to run the project locally on Windows.

Prerequisites

- Python 3.11
- Git
- VS Code or Jupyter Notebook

Step 1: Clone the Repository

git clone https://github.com/bilalshotzz20-debug/churn-intelligence-project.git

Step 2: Navigate to the Project

cd churn-intelligence-project

Step 3: Create a Virtual Environment

python -m venv venv

Step 4: Activate the Environment

venv\Scripts\activate

Step 5: Install Dependencies

pip install -r requirements.txt

Step 6: Run the Analysis Notebook

jupyter notebook notebooks/01_end_to_end_analysis.ipynb

Execute the notebook cells in order to reproduce the analysis and modeling workflow.

Step 7: Launch the Dashboard

streamlit run app/streamlit_app.py

The dashboard will open in your default browser.

---

📁 Project Documentation

File| Description
"README.md"| Project overview and setup instructions
"notebooks/01_end_to_end_analysis.ipynb"| Complete analysis and modeling workflow
"reports/business_memo.md"| Executive business recommendation memo
"reports/chart_*.png"| Saved analytical visualizations
"models/"| Serialized model and supporting artifacts
"app/streamlit_app.py"| Interactive business intelligence dashboard

---

🧪 Limitations & Future Improvements

Although the project demonstrates a complete predictive analytics workflow, several improvements are recommended before production deployment.

1. Temporal Data

The dataset is cross-sectional. Adding monthly customer activity, service usage, complaints, and support-ticket histories could improve predictive capability.

2. Probability Calibration

SMOTE can affect probability calibration. Platt Scaling or Isotonic Regression should be evaluated before using probabilities for financial budgeting.

3. Feature Redundancy

Correlated spending features may create overlapping explanations. L1 regularization and feature-selection experiments could improve model simplicity.

4. Retention Experimentation

The assumed 30% retention success rate and $20 offer cost require validation through real campaign data and controlled A/B testing.

5. Model Monitoring

A production implementation should monitor:

- Data quality and schema changes.
- Prediction distribution.
- Model performance drift.
- Probability calibration.
- Customer churn trends.
- Actual retention campaign outcomes.

6. Automated Deployment

Future development could include scheduled scoring, automated reporting, model versioning, and cloud deployment.

---

🎓 Skills Demonstrated

This project demonstrates practical capabilities across multiple data science and business intelligence disciplines.

Skill| Practical Implementation
Data Engineering| Bronze, Silver, and Gold data pipeline
Data Cleaning| Missing-value handling and validation
Exploratory Data Analysis| Customer churn patterns and segmentation
Statistical Thinking| Simpson's Paradox investigation
Feature Engineering| Tenure, spending, and service-adoption features
Machine Learning| Classification and model comparison
Imbalanced Learning| SMOTE and pipeline-based training
Model Evaluation| ROC-AUC, PR-AUC, precision, recall, and F1
Explainable AI| Global and local SHAP analysis
Business Intelligence| Customer risk segmentation
Financial Analytics| Revenue at risk and retention ROI
Dashboard Development| Interactive Streamlit application
Reproducibility| Saved datasets, models, and analysis artifacts
Version Control| Git and GitHub

---

👨‍💻 Author

Bilal Ahmed
Aspiring Data Scientist | Data Analyst | AI Enthusiast

Interested in transforming complex datasets into meaningful insights, predictive systems, and practical business solutions.

Connect With Me

- 💼 LinkedIn: "Bilal Ahmed" (https://www.linkedin.com/in/bilal-ahmed-a571a1349)
- 📧 Email: "bilalshotzz20@gmail.com" (mailto:bilalshotzz20@gmail.com)
- 🐙 GitHub: "@bilalshotzz20-debug" (https://github.com/bilalshotzz20-debug)

---

⭐ Explore the Project

Churn Prediction & Retention Intelligence System

"View Source Code on GitHub" (https://github.com/bilalshotzz20-debug/churn-intelligence-project)

If you find this project interesting, consider giving the repository a ⭐.

---

Built with Python, Machine Learning, Explainable AI, and a business-first mindset.
