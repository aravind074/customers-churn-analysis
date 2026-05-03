# Customer Churn Prediction

Predicting which telecom customers are likely to leave using machine learning. I compared Logistic Regression and Random Forest models, then visualized the results and key churn drivers in a way that's easy to explain to non-technical stakeholders.

---

## Background

Customer churn is a big problem for telecom companies — roughly 1 in 4 customers leaves each year. I wanted to see if it's possible to predict which customers are at risk before they actually leave, so the business can act early.

**What I did:**
- Downloaded the IBM Telco churn dataset (7,043 customers, 21 features)
- Cleaned the data: handled nulls, encoded categorical columns (contract type, internet service, etc.), created tenure buckets
- Ran Logistic Regression and Random Forest — compared accuracy, AUC, and recall on churners
- Built charts to explain churn patterns to a non-technical audience

---

## Results

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | ~76% | ~0.81 |
| Random Forest | ~85% | ~0.87 |

**Top 3 churn drivers found:**
1. Month-to-month contracts — highest churn rate by far
2. No tech support — customers without it leave more
3. Fiber optic internet — surprisingly higher churn than DSL

---

## Charts

| Churn Risk Factors | Contract Impact |
|---|---|
| ![risk](outputs/charts/churn_risk_factors.png) | ![contract](outputs/charts/contract_impact.png) |

| ROC Curve | Feature Importance |
|---|---|
| ![roc](outputs/charts/roc_curve.png) | ![importance](outputs/charts/feature_importance.png) |

---

## How to run

```bash
pip install -r requirements.txt
python src/preprocessing.py   # clean + encode data
python src/model.py           # train models, print results, save charts
python src/visualize.py       # stakeholder-ready visualizations
```

Place the Kaggle dataset as `data/churn_dataset.csv`, or the scripts will auto-generate a sample dataset.

---

## Files

```
customer-churn-analysis/
├── requirements.txt
├── src/
│   ├── preprocessing.py    # cleaning, encoding, feature engineering
│   ├── model.py            # LR + RF training, evaluation, cross-validation
│   └── visualize.py        # 6 stakeholder charts (Matplotlib + Seaborn)
├── data/
│   ├── churn_dataset.csv   # raw data
│   └── churn_cleaned.csv   # after preprocessing
└── outputs/
    └── charts/             # 10 saved charts
```

---

## Tech used

Python · Pandas · Scikit-learn · Matplotlib · Seaborn · NumPy

---

## Dataset

IBM Telco Customer Churn — available on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
