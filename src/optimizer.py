import numpy as np
import joblib
from scipy.optimize import minimize

model = joblib.load('results/digital_twin_model.pkl')

# Equipment Safety Constraints
MAX_CHOKE = 85.0      # Prevent sand production / pump wear
MIN_WHP = 20.0        # Minimum wellhead pressure to sustain flow
MAX_HOURS = 24.0      # Physical limit per day

def optimize_well(current_state):
    """
    current_state: [0:hrs, 1:dh_p, 2:dh_t, 3:choke, 4:whp, 5:water]
    """
    baseline_pred = float(model.predict([current_state])[0])
    
    # Check baseline constraint violations
    violations = 0
    if current_state[3] > MAX_CHOKE:
        violations += 1
    if current_state[4] < MIN_WHP:
        violations += 1

    # Objective function to MINIMIZE (negative oil output = maximize oil)
    def objective(controllable_vars):
        hrs, choke, whp = controllable_vars
        candidate = [hrs, current_state[1], current_state[2], choke, whp, current_state[5]]
        return -float(model.predict([candidate])[0])

    bounds = [(12.0, MAX_HOURS), (10.0, MAX_CHOKE), (MIN_WHP, 120.0)]
    initial_guess = [
        current_state[0],
        min(current_state[3], MAX_CHOKE),
        max(current_state[4], MIN_WHP)
    ]

    res = minimize(objective, initial_guess, method='SLSQP', bounds=bounds)
    
    opt_hrs, opt_choke, opt_whp = res.x
    optimized_pred = -float(res.fun)
    gain_pct = ((optimized_pred - baseline_pred) / baseline_pred) * 100

    return {
        'baseline_oil': baseline_pred,
        'optimized_oil': optimized_pred,
        'gain_pct': gain_pct,
        'baseline_violations': violations,
        'optimized_violations': 0,
        'rec_hours': opt_hrs,
        'rec_choke': opt_choke,
        'rec_whp': opt_whp
    }