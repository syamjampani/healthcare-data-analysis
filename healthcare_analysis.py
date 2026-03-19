"""
healthcare_analysis.py
End-to-end exploratory data analysis on a healthcare claims dataset.
Author: Syam Satyajit Jampani
GitHub: github.com/syamjampani
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid', palette='muted')
os.makedirs('outputs', exist_ok=True)

# ── 1. Load Data ──────────────────────────────────────────────────────────────
print("=" * 60)
print("HEALTHCARE CLAIMS DATA ANALYSIS")
print("=" * 60)

df = pd.read_csv('data/healthcare_claims.csv', parse_dates=['claim_date', 'discharge_date'])
print(f"\nDataset loaded: {len(df):,} records, {df.shape[1]} columns")

# ── 2. Data Profiling ─────────────────────────────────────────────────────────
print("\n--- DATA PROFILING ---")
print(df.dtypes)
print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
print(f"\nDuplicate claim IDs: {df['claim_id'].duplicated().sum()}")
print(f"\nClaim Amount Stats:\n{df['claim_amount'].describe().round(2)}")

# ── 3. Data Cleaning ──────────────────────────────────────────────────────────
print("\n--- DATA CLEANING ---")
before = len(df)
df['paid_amount'] = df['paid_amount'].fillna(df['paid_amount'].median())
df['claim_year']  = df['claim_date'].dt.year
df['claim_month'] = df['claim_date'].dt.month
df['claim_month_name'] = df['claim_date'].dt.strftime('%b')
print(f"Null paid_amount values imputed with median.")
print(f"Records before cleaning: {before:,} | After: {len(df):,}")

# ── 4. Demographics Analysis ──────────────────────────────────────────────────
print("\n--- DEMOGRAPHICS ---")
print(f"Gender distribution:\n{df['gender'].value_counts()}")
print(f"\nAge distribution (mean): {df['age'].mean():.1f} years")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
df['age'].hist(bins=30, ax=axes[0], color='steelblue', edgecolor='white')
axes[0].set_title('Patient Age Distribution', fontsize=13)
axes[0].set_xlabel('Age')
axes[0].set_ylabel('Count')

df['gender'].value_counts().plot(kind='bar', ax=axes[1], color=['steelblue', 'coral'], edgecolor='white')
axes[1].set_title('Claims by Gender', fontsize=13)
axes[1].set_xlabel('Gender')
axes[1].set_ylabel('Number of Claims')
axes[1].tick_params(axis='x', rotation=0)
plt.tight_layout()
plt.savefig('outputs/demographics.png', dpi=150)
plt.close()
print("Saved: outputs/demographics.png")

# ── 5. Claim Cost Distribution ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
df['claim_amount'].clip(upper=df['claim_amount'].quantile(0.99)).hist(
    bins=50, ax=axes[0], color='teal', edgecolor='white')
axes[0].set_title('Claim Amount Distribution (99th pct cap)', fontsize=13)
axes[0].set_xlabel('Claim Amount ($)')
axes[0].set_ylabel('Frequency')

sns.boxplot(data=df, x='payer', y='claim_amount', ax=axes[1], palette='Set2')
axes[1].set_title('Claim Amount by Payer', fontsize=13)
axes[1].set_xlabel('Payer')
axes[1].set_ylabel('Claim Amount ($)')
axes[1].tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig('outputs/claim_cost_distribution.png', dpi=150)
plt.close()
print("Saved: outputs/claim_cost_distribution.png")

# ── 6. Top Diagnosis & Procedure Codes ───────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

top_dx = df['diagnosis_code'].value_counts().head(10)
top_dx.plot(kind='barh', ax=axes[0], color='steelblue', edgecolor='white')
axes[0].set_title('Top 10 Diagnosis Codes', fontsize=13)
axes[0].set_xlabel('Number of Claims')
axes[0].invert_yaxis()

top_px = df['procedure_code'].value_counts().head(10)
top_px.plot(kind='barh', ax=axes[1], color='coral', edgecolor='white')
axes[1].set_title('Top 10 Procedure Codes', fontsize=13)
axes[1].set_xlabel('Number of Claims')
axes[1].invert_yaxis()
plt.tight_layout()
plt.savefig('outputs/top_codes.png', dpi=150)
plt.close()
print("Saved: outputs/top_codes.png")

# ── 7. Monthly Utilization Trends ────────────────────────────────────────────
monthly = df.groupby('claim_month').agg(
    total_claims=('claim_id', 'count'),
    avg_claim_amount=('claim_amount', 'mean'),
    total_paid=('paid_amount', 'sum')
).reset_index()

fig, ax1 = plt.subplots(figsize=(12, 5))
ax2 = ax1.twinx()
ax1.bar(monthly['claim_month'], monthly['total_claims'], color='steelblue', alpha=0.7, label='Total Claims')
ax2.plot(monthly['claim_month'], monthly['avg_claim_amount'], color='coral', marker='o', linewidth=2, label='Avg Claim Amount')
ax1.set_xlabel('Month')
ax1.set_ylabel('Total Claims', color='steelblue')
ax2.set_ylabel('Avg Claim Amount ($)', color='coral')
ax1.set_title('Monthly Claims Volume and Average Claim Amount', fontsize=13)
ax1.set_xticks(range(1, 13))
ax1.set_xticklabels(['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'])
fig.legend(loc='upper right', bbox_to_anchor=(1, 1), bbox_transform=ax1.transAxes)
plt.tight_layout()
plt.savefig('outputs/monthly_utilization.png', dpi=150)
plt.close()
print("Saved: outputs/monthly_utilization.png")

# ── 8. Regional Heatmap ───────────────────────────────────────────────────────
region_month = df.pivot_table(index='region', columns='claim_month', values='claim_id', aggfunc='count')
region_month.columns = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
plt.figure(figsize=(14, 5))
sns.heatmap(region_month, annot=True, fmt=',', cmap='YlOrRd', linewidths=0.5)
plt.title('Claim Volume Heatmap by Region and Month', fontsize=13)
plt.tight_layout()
plt.savefig('outputs/regional_heatmap.png', dpi=150)
plt.close()
print("Saved: outputs/regional_heatmap.png")

# ── 9. Age vs Claim Amount Correlation ───────────────────────────────────────
corr = df[['age', 'claim_amount', 'paid_amount', 'los_days']].corr()
print(f"\nCorrelation Matrix:\n{corr.round(3)}")

sample = df.sample(min(5000, len(df)), random_state=42)
plt.figure(figsize=(8, 5))
plt.scatter(sample['age'], sample['claim_amount'], alpha=0.3, color='steelblue', s=10)
plt.title('Age vs Claim Amount', fontsize=13)
plt.xlabel('Patient Age')
plt.ylabel('Claim Amount ($)')
plt.tight_layout()
plt.savefig('outputs/age_vs_claim.png', dpi=150)
plt.close()
print("Saved: outputs/age_vs_claim.png")

# ── 10. High-Cost Claim Outliers ──────────────────────────────────────────────
threshold = df['claim_amount'].quantile(0.95)
outliers  = df[df['claim_amount'] > threshold]
print(f"\nHigh-cost claims (>95th pct, ${threshold:,.0f}): {len(outliers):,} records ({len(outliers)/len(df)*100:.1f}%)")
print(f"Avg cost of high-cost claims: ${outliers['claim_amount'].mean():,.2f}")
print(f"Top diagnosis in high-cost claims:\n{outliers['diagnosis_code'].value_counts().head(5)}")

# ── 11. Readmission Analysis ──────────────────────────────────────────────────
readmit_rate = df.groupby('diagnosis_code')['readmission_flag'].mean().sort_values(ascending=False)
print(f"\nReadmission rate by top diagnosis codes:\n{readmit_rate.head(10).round(3)}")

plt.figure(figsize=(10, 5))
readmit_rate.head(10).plot(kind='bar', color='salmon', edgecolor='white')
plt.title('Readmission Rate by Diagnosis Code', fontsize=13)
plt.xlabel('Diagnosis Code')
plt.ylabel('Readmission Rate')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('outputs/readmission_rate.png', dpi=150)
plt.close()
print("Saved: outputs/readmission_rate.png")

print("\n" + "=" * 60)
print("ANALYSIS COMPLETE. All outputs saved to /outputs folder.")
print("=" * 60)
