"""
scripts/data_cleaning.py  —  Customer Churn Prediction
Cleans the Telco churn dataset with label encoding and feature selection.
Dataset: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
         Place as data/telco_churn.csv  (or run generate_sample.py)
"""
import pandas as pd
import numpy as np
from pathlib import Path

RAW = Path('data/telco_churn.csv')
OUT = Path('data/churn_clean.csv')

# ── Generate sample if real data not present ──────────────────
def generate_sample(n: int = 7043, seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)
    senior  = np.random.choice([0, 1], n, p=[0.84, 0.16])
    tenure  = np.random.randint(0, 72, n)
    monthly = np.random.uniform(18, 120, n).round(2)
    churned = ((monthly > 80) | (tenure < 6)).astype(int)
    churned = np.where(np.random.random(n) < 0.26, 1, churned)
    return pd.DataFrame({
        'customerID':         [f'CUST-{i:05d}' for i in range(n)],
        'gender':             np.random.choice(['Male','Female'], n),
        'SeniorCitizen':      senior,
        'Partner':            np.random.choice(['Yes','No'], n),
        'Dependents':         np.random.choice(['Yes','No'], n),
        'tenure':             tenure,
        'PhoneService':       np.random.choice(['Yes','No'], n, p=[0.9, 0.1]),
        'MultipleLines':      np.random.choice(['Yes','No','No phone service'], n),
        'InternetService':    np.random.choice(['DSL','Fiber optic','No'], n, p=[0.34,0.44,0.22]),
        'OnlineSecurity':     np.random.choice(['Yes','No','No internet service'], n),
        'TechSupport':        np.random.choice(['Yes','No','No internet service'], n),
        'Contract':           np.random.choice(['Month-to-month','One year','Two year'], n, p=[0.55,0.25,0.20]),
        'PaperlessBilling':   np.random.choice(['Yes','No'], n),
        'PaymentMethod':      np.random.choice(['Electronic check','Mailed check',
                                                'Bank transfer','Credit card'], n),
        'MonthlyCharges':     monthly,
        'TotalCharges':       (monthly * tenure + np.random.normal(0, 50, n)).clip(0).round(2),
        'Churn':              np.where(churned, 'Yes', 'No'),
    })

def load_or_generate() -> pd.DataFrame:
    if RAW.exists():
        df = pd.read_csv(RAW)
        print(f"Loaded: {RAW}")
    else:
        print("Dataset not found. Generating sample data…")
        df = generate_sample()
        RAW.parent.mkdir(exist_ok=True)
        df.to_csv(RAW, index=False)
        print(f"Sample saved → {RAW}")
    return df

def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # TotalCharges may be blank string → coerce
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    nulls = df['TotalCharges'].isna().sum()
    df['TotalCharges'].fillna(df['MonthlyCharges'] * df['tenure'], inplace=True)
    print(f"Filled {nulls} null TotalCharges")

    # Binary target
    df['Churn_Binary'] = (df['Churn'] == 'Yes').astype(int)

    # Tenure buckets
    df['Tenure_Group'] = pd.cut(df['tenure'],
                                 bins=[0, 12, 24, 48, 72],
                                 labels=['0-12m', '13-24m', '25-48m', '49-72m'])

    # Label encode binary yes/no columns
    binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
    for col in binary_cols:
        df[col + '_enc'] = (df[col] == 'Yes').astype(int)

    # Ordinal: Contract type
    contract_map = {'Month-to-month': 0, 'One year': 1, 'Two year': 2}
    df['Contract_enc'] = df['Contract'].map(contract_map)

    # Internet service
    internet_map = {'No': 0, 'DSL': 1, 'Fiber optic': 2}
    df['Internet_enc'] = df['InternetService'].map(internet_map)

    # Has tech support (bundled)
    df['TechSupport_enc'] = (df['TechSupport'] == 'Yes').astype(int)

    # Monthly charge buckets
    df['Charge_Tier'] = pd.cut(df['MonthlyCharges'],
                                bins=[0, 35, 65, 90, 150],
                                labels=['Low', 'Medium', 'High', 'Premium'])

    print(f"Churn rate: {df['Churn_Binary'].mean()*100:.1f}%")
    print(f"Clean shape: {df.shape}")
    return df

if __name__ == '__main__':
    df = load_or_generate()
    df = clean(df)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved → {OUT}")
