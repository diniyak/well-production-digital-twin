import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from sklearn.metrics import root_mean_squared_error, r2_score

os.makedirs('results', exist_ok=True)

# 1. Load Data (handles both Excel files disguised as CSV and real CSVs)
try:
    excel_file = pd.ExcelFile('data/well_data.csv', engine='openpyxl')
    print("Excel sheets found:", excel_file.sheet_names)
    # Pick the Daily Production sheet if it exists, otherwise the first data sheet
    sheet_to_use = next((s for s in excel_file.sheet_names if 'Daily' in s), excel_file.sheet_names[0])
    print("Loading sheet:", sheet_to_use)
    df = pd.read_excel(excel_file, sheet_name=sheet_to_use)
except Exception:
    df = pd.read_csv('data/well_data.csv', encoding='latin1')

print("Columns found:", list(df.columns))

# Expected Volve columns
features = ['ON_STREAM_HRS', 'AVG_DOWNHOLE_PRESSURE', 'AVG_DOWNHOLE_TEMPERATURE', 
            'AVG_CHOKE_SIZE_P', 'AVG_WHP_P', 'BORE_WATER_VOL']
target = 'BORE_OIL_VOL'

# Fallback: auto-map numeric columns if names differ
if not all(col in df.columns for col in features + [target]):
    print("Using automatic numeric column mapping...")
    num_df = df.select_dtypes(include=[np.number]).dropna(axis=1, how='all')
    features = list(num_df.columns[:6])
    target = num_df.columns[-1]
    print(f"Mapped Features: {features} -> Target: {target}")

for col in features + [target]:
    if df[col].dtype == object:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', ''), errors='coerce')

df = df[features + [target]].dropna()
df = df[df[target] > 0]

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Baseline Model
baseline = LinearRegression()
baseline.fit(X_train, y_train)
base_preds = baseline.predict(X_test)
base_rmse = root_mean_squared_error(y_test, base_preds)

# 3. Digital Twin Surrogate Model (XGBoost)
twin_model = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=6, random_state=42)
twin_model.fit(X_train, y_train)
twin_preds = twin_model.predict(X_test)
twin_rmse = root_mean_squared_error(y_test, twin_preds)
twin_r2 = r2_score(y_test, twin_preds)

print(f"\n--- SUCCESS! MODEL SAVED ---")
print(f"Baseline RMSE: {base_rmse:.2f}")
print(f"Digital Twin (XGBoost) RMSE: {twin_rmse:.2f} | R2 Score: {twin_r2:.4f}")

results_df = pd.DataFrame({
    'Model': ['Baseline (Linear/Fixed)', 'Digital Twin (XGBoost)'],
    'RMSE': [base_rmse, twin_rmse],
    'R2_Score': [r2_score(y_test, base_preds), twin_r2]
})
results_df.to_csv('results/model_metrics.csv', index=False)
joblib.dump(twin_model, 'results/digital_twin_model.pkl')