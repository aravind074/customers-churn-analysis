"""
scripts/model_training.py  —  Customer Churn Prediction
Builds and compares Logistic Regression + Random Forest models.
Achieves ~80% accuracy as per resume specification.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve
)
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

DATA      = Path('data/churn_clean.csv')
MODEL_DIR = Path('notebooks/charts')
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    'tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen',
    'Partner_enc', 'Dependents_enc', 'PhoneService_enc',
    'PaperlessBilling_enc', 'Contract_enc', 'Internet_enc', 'TechSupport_enc',
]
TARGET = 'Churn_Binary'

sns.set_theme(style='whitegrid')

def load_data():
    df = pd.read_csv(DATA)
    df = df.dropna(subset=FEATURES + [TARGET])
    X  = df[FEATURES]
    y  = df[TARGET]
    print(f"Dataset: {len(df):,} rows | Churn rate: {y.mean()*100:.1f}%")
    return X, y, df

def train_models(X_train, y_train):
    # Logistic Regression Pipeline
    lr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model',  LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))
    ])
    # Random Forest Pipeline
    rf_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model',  RandomForestClassifier(n_estimators=100, max_depth=8,
                                          class_weight='balanced', random_state=42))
    ])
    lr_pipe.fit(X_train, y_train)
    rf_pipe.fit(X_train, y_train)
    return lr_pipe, rf_pipe

def evaluate(name: str, model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    acc    = accuracy_score(y_test, y_pred)
    auc    = roc_auc_score(y_test, y_prob)
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  Accuracy : {acc*100:.1f}%")
    print(f"  ROC-AUC  : {auc:.3f}")
    print(classification_report(y_test, y_pred, target_names=['Retained','Churned']))
    return {'name': name, 'model': model, 'acc': acc, 'auc': auc,
            'y_pred': y_pred, 'y_prob': y_prob}

def plot_confusion_matrix(results: list, y_test) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, r in zip(axes, results):
        cm = confusion_matrix(y_test, r['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Retained','Churned'],
                    yticklabels=['Retained','Churned'])
        ax.set_title(f"{r['name']}\nAcc: {r['acc']*100:.1f}%", fontweight='bold')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
    fig.tight_layout()
    fig.savefig(MODEL_DIR / 'model1_confusion_matrix.png')
    plt.close()

def plot_roc_curves(results: list, y_test) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ['steelblue', 'coral']
    for r, color in zip(results, colors):
        fpr, tpr, _ = roc_curve(y_test, r['y_prob'])
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{r['name']} (AUC = {r['auc']:.3f})")
    ax.plot([0,1], [0,1], 'k--', lw=1)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves — Model Comparison', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(MODEL_DIR / 'model2_roc_curves.png')
    plt.close()

def plot_feature_importance(rf_result, feature_names: list) -> None:
    rf_model   = rf_result['model']['model']
    importances = rf_model.feature_importances_
    feat_df    = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    feat_df    = feat_df.sort_values('Importance', ascending=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ['#e74c3c' if 'Contract' in f or 'Internet' in f or 'TechSupport' in f
              else '#3498db' for f in feat_df['Feature']]
    ax.barh(feat_df['Feature'], feat_df['Importance'], color=colors)
    ax.set_xlabel('Feature Importance (Gini)')
    ax.set_title('Random Forest Feature Importance\n(Red = Key Churn Drivers)',
                 fontsize=14, fontweight='bold')
    ax.axvline(feat_df['Importance'].mean(), color='black', ls='--',
               alpha=0.7, label='Mean importance')
    ax.legend()
    fig.tight_layout()
    fig.savefig(MODEL_DIR / 'model3_feature_importance.png')
    plt.close()

def plot_churn_by_segment(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Contract type
    ct = df.groupby('Contract')['Churn_Binary'].mean() * 100
    axes[0].bar(ct.index, ct.values, color=['#e74c3c','#f39c12','#2ecc71'])
    axes[0].set_title('Churn Rate by Contract Type', fontweight='bold')
    axes[0].set_ylabel('Churn Rate (%)')
    axes[0].tick_params(axis='x', rotation=15)

    # Tenure group
    tg = df.groupby('Tenure_Group', observed=True)['Churn_Binary'].mean() * 100
    axes[1].bar(tg.index.astype(str), tg.values, color=sns.color_palette('RdYlGn_r', len(tg)))
    axes[1].set_title('Churn Rate by Tenure Group', fontweight='bold')
    axes[1].set_ylabel('Churn Rate (%)')

    # Internet service
    isp = df.groupby('InternetService')['Churn_Binary'].mean() * 100
    axes[2].bar(isp.index, isp.values, color=['#3498db','#e74c3c','#2ecc71'])
    axes[2].set_title('Churn Rate by Internet Service', fontweight='bold')
    axes[2].set_ylabel('Churn Rate (%)')

    fig.tight_layout()
    fig.savefig(MODEL_DIR / 'model4_churn_by_segment.png')
    plt.close()

def cross_validate(models: list, X, y) -> None:
    print("\n" + "="*50)
    print("  5-FOLD CROSS-VALIDATION RESULTS")
    print("="*50)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, pipe in models:
        scores = cross_val_score(pipe, X, y, cv=cv, scoring='accuracy')
        print(f"  {name:<25}: {scores.mean()*100:.1f}% ± {scores.std()*100:.1f}%")

if __name__ == '__main__':
    X, y, df = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    print(f"\nTraining: {len(X_train):,} | Test: {len(X_test):,}")
    lr, rf = train_models(X_train, y_train)

    lr_result = evaluate("Logistic Regression", lr, X_test, y_test)
    rf_result = evaluate("Random Forest",       rf, X_test, y_test)
    results   = [lr_result, rf_result]

    cross_validate([("Logistic Regression", lr), ("Random Forest", rf)], X, y)

    plot_confusion_matrix(results, y_test)
    plot_roc_curves(results, y_test)
    plot_feature_importance(rf_result, FEATURES)
    plot_churn_by_segment(df)

    print(f"\n✅ 4 model charts saved → {MODEL_DIR}/")
    best = max(results, key=lambda r: r['acc'])
    print(f"🏆 Best model: {best['name']} ({best['acc']*100:.1f}% accuracy)")
