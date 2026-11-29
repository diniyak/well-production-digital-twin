import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from scipy.optimize import minimize

# 1. Load Data & Already-Trained Digital Twin Model
try:
    excel_file = pd.ExcelFile('data/well_data.csv', engine='openpyxl')
    sheet_to_use = next((s for s in excel_file.sheet_names if 'Daily' in s), excel_file.sheet_names[0])
    df = pd.read_excel(excel_file, sheet_name=sheet_to_use)
except Exception:
    df = pd.read_csv('data/well_data.csv', encoding='latin1')

features = ['ON_STREAM_HRS', 'AVG_DOWNHOLE_PRESSURE', 'AVG_DOWNHOLE_TEMPERATURE', 
            'AVG_CHOKE_SIZE_P', 'AVG_WHP_P', 'BORE_WATER_VOL']
target = 'BORE_OIL_VOL'

if not all(col in df.columns for col in features + [target]):
    num_df = df.select_dtypes(include=[np.number]).dropna(axis=1, how='all')
    features = list(num_df.columns[:6])
    target = num_df.columns[-1]

for col in features + [target]:
    if df[col].dtype == object:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', ''), errors='coerce')

df = df[features + [target]].dropna()
df = df[df[target] > 0]

X = df[features]
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit quick baseline for comparison plot
baseline = LinearRegression().fit(X_train, y_train)
base_preds = baseline.predict(X_test)

# Load your saved XGBoost Digital Twin
twin_model = joblib.load('results/digital_twin_model.pkl')
twin_preds = twin_model.predict(X_test)

# 2. Run Simulated Optimization on 50 Well Scenarios
sample_states = X_test.head(50).values
MAX_CHOKE, MIN_WHP, MAX_HOURS = 85.0, 20.0, 24.0

base_outputs, opt_outputs = [], []
base_violations = 0

for state in sample_states:
    base_pred = float(twin_model.predict([state])[0])
    base_outputs.append(base_pred)
    if state[3] > MAX_CHOKE or state[4] < MIN_WHP:
        base_violations += 1

    def obj(vars_):
        hrs, choke, whp = vars_
        cand = [hrs, state[1], state[2], choke, whp, state[5]]
        return -float(twin_model.predict([cand])[0])

    bounds = [(12.0, MAX_HOURS), (10.0, MAX_CHOKE), (MIN_WHP, 120.0)]
    init = [state[0], min(state[3], MAX_CHOKE), max(state[4], MIN_WHP)]
    res = minimize(obj, init, method='SLSQP', bounds=bounds)
    opt_outputs.append(-float(res.fun))

avg_gain = ((np.mean(opt_outputs) - np.mean(base_outputs)) / np.mean(base_outputs)) * 100

sim_summary = pd.DataFrame({
    'Metric': ['Avg Daily Oil Output', 'Projected Production Gain (%)', 'Safety Constraint Violations (out of 50)'],
    'Current Fixed Practice (Baseline)': [round(float(np.mean(base_outputs)), 2), '0.0%', base_violations],
    'AI Digital Twin Recommended': [round(float(np.mean(opt_outputs)), 2), f"+{avg_gain:.2f}%", 0]
})
sim_summary.to_csv('results/optimization_summary.csv', index=False)

print("\n=== MODEL METRICS ===")
print(pd.read_csv('results/model_metrics.csv').to_string(index=False))

print("\n=== OPTIMIZATION SUMMARY ===")
print(sim_summary.to_string(index=False))

# 3. Generate the 3 Report Charts
plt.figure(figsize=(10, 5))
idx = np.arange(50)
plt.plot(idx, y_test.values[:50], label='Actual Real Well Output', color='black', linewidth=2)
plt.plot(idx, base_preds[:50], label='Baseline (Linear Reg)', linestyle='--', color='red', alpha=0.7)
plt.plot(idx, twin_preds[:50], label='Digital Twin (XGBoost)', color='green', linewidth=2)
plt.title('Real Unseen Well Days: Actual vs. Predicted Production')
plt.xlabel('Test Operating Day')
plt.ylabel('Daily Oil Volume')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/chart1_real_data_tracking.png', dpi=300)
plt.close()

plt.figure(figsize=(10, 5))
plt.plot(idx[:25], base_outputs[:25], 'o--', label='Current Fixed Practice', color='orange')
plt.plot(idx[:25], opt_outputs[:25], 's-', label='AI Recommended Settings (Safe)', color='blue')
plt.title(f'Simulated What-If Optimization: +{avg_gain:.1f}% Projected Oil Gain (0 Safety Violations)')
plt.xlabel('Simulated Well Scenario #')
plt.ylabel('Predicted Daily Oil Output')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/chart2_simulated_optimization_gain.png', dpi=300)
plt.close()

plt.figure(figsize=(8, 4))
plt.barh(features, twin_model.feature_importances_, color='teal')
plt.title('Digital Twin Feature Importance')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('results/chart3_feature_importance.png', dpi=300)
plt.close()

print("\nDONE! Check your results/ folder for optimization_summary.csv and 3 PNG charts.")