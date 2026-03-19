"""
generate_data.py
Generates a synthetic healthcare claims dataset for analysis.
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)

NUM_RECORDS = 50000  # Increase to 2_000_000 for full-scale run

diagnosis_codes = ['Z00', 'J06', 'I10', 'E11', 'M54', 'K21', 'F41', 'J45', 'N39', 'R10']
procedure_codes = ['99213', '93000', '80053', '71046', '99232', '36415', '99214', '97110', '99203', '70553']
regions         = ['Northeast', 'Southeast', 'Midwest', 'Southwest', 'West']
payers          = ['Medicare', 'Medicaid', 'BlueCross', 'Aetna', 'UnitedHealth', 'Cigna']
genders         = ['Male', 'Female']

data = {
    'claim_id':        [f'CLM{str(i).zfill(8)}' for i in range(1, NUM_RECORDS + 1)],
    'patient_id':      [f'PAT{str(np.random.randint(1, 500000)).zfill(7)}' for _ in range(NUM_RECORDS)],
    'age':             np.random.randint(1, 90, NUM_RECORDS),
    'gender':          np.random.choice(genders, NUM_RECORDS),
    'region':          np.random.choice(regions, NUM_RECORDS),
    'payer':           np.random.choice(payers, NUM_RECORDS),
    'diagnosis_code':  np.random.choice(diagnosis_codes, NUM_RECORDS),
    'procedure_code':  np.random.choice(procedure_codes, NUM_RECORDS),
    'claim_amount':    np.round(np.random.exponential(scale=1500, size=NUM_RECORDS) + 100, 2),
    'paid_amount':     None,
    'claim_date':      pd.date_range(start='2021-01-01', periods=NUM_RECORDS, freq='1min').strftime('%Y-%m-%d'),
    'discharge_date':  None,
    'los_days':        np.random.randint(0, 15, NUM_RECORDS),
    'readmission_flag': np.random.choice([0, 1], NUM_RECORDS, p=[0.85, 0.15]),
}

df = pd.DataFrame(data)
df['paid_amount']     = np.round(df['claim_amount'] * np.random.uniform(0.6, 1.0, NUM_RECORDS), 2)
df['discharge_date']  = (pd.to_datetime(df['claim_date']) + pd.to_timedelta(df['los_days'], unit='d')).dt.strftime('%Y-%m-%d')

# Introduce some nulls to simulate real-world data quality issues
null_idx = np.random.choice(df.index, size=int(NUM_RECORDS * 0.03), replace=False)
df.loc[null_idx, 'paid_amount'] = np.nan

os.makedirs('data', exist_ok=True)
df.to_csv('data/healthcare_claims.csv', index=False)
print(f"Dataset generated: {NUM_RECORDS:,} records -> data/healthcare_claims.csv")
