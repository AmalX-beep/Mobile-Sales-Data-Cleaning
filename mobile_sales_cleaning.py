import uuid
import numpy as np
import pandas as pd

df = pd.read_csv("mobile_sales_dirty.csv")

df_clean = df.copy()
df_clean['TransactionID'] = df_clean['TransactionID'].apply(lambda x: str(uuid.uuid4()) if pd.isna(x) else str(x).strip().lower())
df_clean['Date'] = df_clean['Date'].astype(str).str.strip()
df_clean.loc[df_clean['Date'].isin(['', 'nan', 'None', 'NaT']), 'Date'] = np.nan
df_clean['Date'] = pd.to_datetime(df_clean['Date'], errors='coerce')
text_cols = [c for c in df_clean.select_dtypes(include='object').columns if c not in ['TransactionID', 'Date']]
num_cols = df_clean.select_dtypes(include=np.number).columns
for col in text_cols:
    df_clean[col] = df_clean[col].apply(lambda x: x.strip().title() if isinstance(x, str) else x)
df_clean['MobileModel'] = df_clean['MobileModel'].fillna('Unknown')
for col in text_cols:
    if col != 'MobileModel' and df_clean[col].isna().any():
        df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])
if df_clean['Date'].isna().any():
    df_clean['Date'] = df_clean['Date'].fillna(df_clean['Date'].mode()[0])
for col in num_cols:
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())
df_clean = df_clean.drop_duplicates()
df_clean['CustomerAge'] = df_clean['CustomerAge'].clip(18, 100)
for col in ['Price', 'UnitsSold', 'TotalRevenue']:
    Q1 = df_clean[col].quantile(0.25)
    Q3 = df_clean[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = max(0, Q1 - 1.5 * IQR)
    upper = Q3 + 1.5 * IQR
    df_clean[col] = df_clean[col].clip(lower, upper)
df_clean.to_csv('mobile_sales_cleaned.csv', index=False)
print('Cleaning Completed')
print('Original:', df.shape)
print('Cleaned:', df_clean.shape)
print('Remaining nulls:\n', df_clean.isna().sum())