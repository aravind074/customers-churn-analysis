"""
scripts/visualize_churn.py  —  Customer Churn Prediction
Seaborn + Matplotlib visualizations to communicate patterns to non-technical stakeholders.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

DATA      = Path('data/churn_clean.csv')
CHART_DIR = Path('notebooks/charts')
CHART_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams['figure.dpi'] = 150
CHURN_PALETTE = {'No': '#2ecc71', 'Yes': '#e74c3c'}

def load():
    return pd.read_csv(DATA)

# ── Plot 1: Churn Overview ────────────────────────────────────
def plot_churn_overview(df: pd.DataFrame) -> None:
    churn_counts = df['Churn'].value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Pie chart
    axes[0].pie(churn_counts.values, labels=['Retained', 'Churned'],
                autopct='%1.1f%%', colors=['#2ecc71','#e74c3c'], startangle=90)
    axes[0].set_title('Overall Churn Distribution', fontsize=13, fontweight='bold')

    # Bar by gender
    gender_churn = df.groupby(['gender','Churn']).size().unstack()
    gender_churn.plot(kind='bar', ax=axes[1], color=['#2ecc71','#e74c3c'],
                      rot=0, width=0.6)
    axes[1].set_title('Churn by Gender', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Gender')
    axes[1].set_ylabel('Count')
    axes[1].legend(['Retained','Churned'])

    fig.suptitle('Customer Churn Overview', fontsize=15, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(CHART_DIR / 'viz1_churn_overview.png', bbox_inches='tight')
    plt.close()

# ── Plot 2: Tenure Distribution by Churn ─────────────────────
def plot_tenure_churn(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.histplot(data=df, x='tenure', hue='Churn', bins=30, ax=axes[0],
                 palette=CHURN_PALETTE, alpha=0.7, kde=True)
    axes[0].set_title('Tenure Distribution by Churn', fontweight='bold')
    axes[0].set_xlabel('Months with Company')

    sns.boxplot(data=df, x='Churn', y='MonthlyCharges',
                palette=CHURN_PALETTE, ax=axes[1])
    axes[1].set_title('Monthly Charges vs. Churn', fontweight='bold')
    axes[1].set_xlabel('Churn Status')
    axes[1].set_ylabel('Monthly Charges ($)')

    fig.tight_layout()
    fig.savefig(CHART_DIR / 'viz2_tenure_charges.png')
    plt.close()

# ── Plot 3: Contract Type Impact ─────────────────────────────
def plot_contract_impact(df: pd.DataFrame) -> None:
    ct = df.groupby('Contract')['Churn_Binary'].mean().reset_index()
    ct.columns = ['Contract', 'Churn_Rate']
    ct['Churn_Rate_Pct'] = ct['Churn_Rate'] * 100
    ct = ct.sort_values('Churn_Rate_Pct', ascending=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(ct['Contract'], ct['Churn_Rate_Pct'],
                  color=['#e74c3c','#f39c12','#2ecc71'], width=0.5)
    ax.bar_label(bars, labels=[f'{v:.1f}%' for v in ct['Churn_Rate_Pct']],
                 padding=5, fontsize=12, fontweight='bold')
    ax.set_ylim(0, ct['Churn_Rate_Pct'].max() * 1.25)
    ax.set_ylabel('Churn Rate (%)')
    ax.set_title('Churn Rate by Contract Type\n(Key Insight: Month-to-month customers churn most)',
                 fontsize=13, fontweight='bold')
    ax.axhline(df['Churn_Binary'].mean()*100, color='navy', ls='--',
               alpha=0.6, label=f"Overall avg: {df['Churn_Binary'].mean()*100:.1f}%")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHART_DIR / 'viz3_contract_impact.png')
    plt.close()

# ── Plot 4: Tech Support & Internet Service ───────────────────
def plot_service_impact(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Tech support
    ts = df.groupby(['TechSupport','Churn']).size().unstack(fill_value=0)
    ts_pct = ts.div(ts.sum(axis=1), axis=0) * 100
    ts_pct.plot(kind='bar', ax=axes[0], color=['#2ecc71','#e74c3c'], rot=30)
    axes[0].set_title('Churn % by Tech Support Status', fontweight='bold')
    axes[0].set_ylabel('Percentage (%)')
    axes[0].legend(['Retained','Churned'])

    # Internet service
    isp = df.groupby(['InternetService','Churn']).size().unstack(fill_value=0)
    isp_pct = isp.div(isp.sum(axis=1), axis=0) * 100
    isp_pct.plot(kind='bar', ax=axes[1], color=['#2ecc71','#e74c3c'], rot=20)
    axes[1].set_title('Churn % by Internet Service', fontweight='bold')
    axes[1].set_ylabel('Percentage (%)')
    axes[1].legend(['Retained','Churned'])

    fig.tight_layout()
    fig.savefig(CHART_DIR / 'viz4_service_impact.png')
    plt.close()

# ── Plot 5: Correlation Heatmap (numeric features) ────────────
def plot_correlation(df: pd.DataFrame) -> None:
    num_cols = ['tenure','MonthlyCharges','TotalCharges','SeniorCitizen',
                'Contract_enc','Internet_enc','TechSupport_enc','Churn_Binary']
    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                mask=mask, ax=ax, square=True, linewidths=0.5)
    ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(CHART_DIR / 'viz5_correlation_heatmap.png')
    plt.close()

# ── Plot 6: Stakeholder Summary Chart ────────────────────────
def plot_stakeholder_summary(df: pd.DataFrame) -> None:
    """Clean, simple chart designed for non-technical audiences."""
    insights = {
        'Month-to-month\ncontracts':  df[df['Contract']=='Month-to-month']['Churn_Binary'].mean()*100,
        'No Tech\nSupport':           df[df['TechSupport']=='No']['Churn_Binary'].mean()*100,
        'Fiber Optic\nInternet':      df[df['InternetService']=='Fiber optic']['Churn_Binary'].mean()*100,
        'Senior\nCitizens':           df[df['SeniorCitizen']==1]['Churn_Binary'].mean()*100,
        'New Customers\n(0-12 months)': df[df['tenure']<=12]['Churn_Binary'].mean()*100,
    }
    overall = df['Churn_Binary'].mean() * 100

    fig, ax = plt.subplots(figsize=(11, 6))
    colors = ['#e74c3c' if v > overall*1.3 else '#f39c12' if v > overall
              else '#2ecc71' for v in insights.values()]
    bars = ax.bar(insights.keys(), insights.values(), color=colors, width=0.6)
    ax.bar_label(bars, labels=[f'{v:.0f}%' for v in insights.values()],
                 padding=5, fontsize=12, fontweight='bold')
    ax.axhline(overall, color='navy', lw=2, ls='--', label=f'Overall avg: {overall:.0f}%')
    ax.set_ylim(0, max(insights.values()) * 1.25)
    ax.set_ylabel('Churn Rate (%)', fontsize=12)
    ax.set_title('Top Churn Risk Factors\n(Percentage of customers who churned in each group)',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(CHART_DIR / 'viz6_stakeholder_summary.png')
    plt.close()

if __name__ == '__main__':
    df = load()
    plot_churn_overview(df)
    plot_tenure_churn(df)
    plot_contract_impact(df)
    plot_service_impact(df)
    plot_correlation(df)
    plot_stakeholder_summary(df)
    print(f"✅ 6 visualization charts saved → {CHART_DIR}/")
