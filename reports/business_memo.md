# Business Memo: Churn Retention Opportunity

**To:** VP of Customer Success  
**From:** Data Analytics Team  
**Date:** 2026  
**Re:** Churn Risk Segmentation & Retention Campaign Recommendation

---

## Executive Summary
A Logistic Regression model with SMOTE achieved **PR-AUC 0.663 / ROC-AUC 0.845** and **78.3% recall** on the held-out test set (catching 293 of 374 actual churners). Targeting 3,717 customers with churn probability >= 0.35 at $20 per retention offer yields an expected **net benefit of $1,248,599** and **ROI of 1,679.6%**, protecting **$3,235,561 in annual recurring revenue (ARR)**.

---

## Who Is Churning?

| Segment | Churn Rate | Share of All Churners |
|---|---|---|
| Month-to-month contract | 42.71% | 88.6% |
| Electronic check payment | 45.29% | 57.3% |
| Fiber optic internet | 41.89% | 69.4% |
| Tenure 0-12 months | 47.44% | 55.5% |
| Internet customers with 0 add-ons | 52.24% | - |

---

## Why They Leave (Top SHAP Drivers)

1. **Short tenure** (`tenure` strongest SHAP driver) - first-year customers churn at ~5x the rate of 4+ year customers
2. **Fiber optic service** - premium price with perceived service/value issues
3. **Month-to-month contract** - no commitment, low switching friction
4. **Electronic check payment** - manual payment friction every billing cycle
5. **Zero internet add-ons** - low switching cost; bundled customers rarely leave

---

## Recommended Actions

1. **First-90-day onboarding program** - highest churn concentration; assign proactive check-ins
2. **Contract conversion offer** - 2 months free on annual upgrade for month-to-month high-risk customers
3. **Auto-pay migration** - $5/month discount to move electronic-check customers to credit-card auto-pay
4. **Fiber optic win-back** - technical support outreach + loyalty discount for high-charge fiber customers
5. **Bundle promotion** - 1 free add-on for internet customers with 0 add-ons (churn drops from 52.2% to 45.8%)

---

## Expected Impact (threshold >= 0.35)

| Metric | Value |
|---|---|
| Customers targeted | 3,717 |
| Offer cost ($20 each) | $74,340 |
| Expected gross LTV saved (24 mo) | $1,322,939 |
| **Net expected benefit** | **$1,248,599** |
| **ROI** | **1,679.6%** |
| **ARR protected** | **$3,235,561** |

---

## Key Analytical Highlight: Simpson's Paradox
Naive `addon_count = 0` showed 21.41% churn - blending phone-only customers (7.40% churn) with internet customers with zero add-ons (52.24% churn). Refined with a `has_internet` interaction to produce `internet_addon_count`, revealing a clean monotonic churn decline from **52.24% (0 add-ons) to 5.28% (6 add-ons)**.

---

## Limitations & Next Steps
- Dataset is cross-sectional; add monthly usage logs + support tickets for richer features
- SMOTE inflates predicted probabilities (High tier avg 78% vs actual 58%); add Platt scaling/isotonic calibration for true expected-value budgeting
- Calibrate retention success rate (currently assumed 30%) and offer cost ($20) with A/B test results
