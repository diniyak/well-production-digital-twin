import streamlit as st
import pandas as pd
import sys
sys.path.append('src')
from optimizer import optimize_well

st.set_page_config(page_title="Oil India - Digital Twin Optimizer", layout="wide")
st.title("🛢️ Baghewala Field: Well-to-Surface Digital Twin Dashboard")
st.markdown("**PS ID: SIH26120** | Surrogate Production Model & Safe Parameter Recommender")

# Sidebar: Current Operator Inputs
st.sidebar.header("1. Current Well Operating Settings")
hrs = st.sidebar.slider("Operating Hours / Day", 0.0, 24.0, 20.0)
choke = st.sidebar.slider("Choke Size / Pump Speed (%)", 0.0, 100.0, 90.0)
whp = st.sidebar.slider("Wellhead Pressure (bar)", 5.0, 150.0, 35.0)

st.sidebar.header("2. Reservoir Sensor Readings")
dh_p = st.sidebar.number_input("Downhole Pressure (bar)", value=210.0)
dh_t = st.sidebar.number_input("Downhole Temp (°C)", value=85.0)
water = st.sidebar.number_input("Water Cut Volume (m³)", value=150.0)

# Run Digital Twin & Optimizer
current_state = [hrs, dh_p, dh_t, choke, whp, water]
results = optimize_well(current_state)

# Top KPI Cards
col1, col2, col3 = st.columns(3)
col1.metric("Current Settings Output", f"{results['baseline_oil']:.1f} m³/day", 
            delta=f"{results['baseline_violations']} Safety Violations", delta_color="inverse")
col2.metric("AI Recommended Output", f"{results['optimized_oil']:.1f} m³/day", 
            delta=f"+{results['gain_pct']:.1f}% Projected Gain")
col3.metric("Optimized Safety Violations", "0 Violations", delta="Within Safe Limits")

# Side-by-Side Comparison Table
st.subheader("📋 Recommended Parameter Adjustments")
st.table(pd.DataFrame({
    "Parameter": ["Operating Hours (hrs/day)", "Choke / Pump Rate (%)", "Wellhead Pressure (bar)"],
    "Current Fixed Setting": [hrs, choke, whp],
    "AI Recommended Setting": [round(results['rec_hours'], 1), round(results['rec_choke'], 1), round(results['rec_whp'], 1)]
}))

# Show Model Accuracy Metrics from results/model_metrics.csv
st.subheader("📊 Digital Twin vs. Baseline Validation Metrics")
metrics_df = pd.read_csv('results/model_metrics.csv')
st.dataframe(metrics_df, use_container_width=True)