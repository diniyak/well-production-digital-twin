# Digital Twin Optimisation for Well Production Operations

**Problem Statement Source:** Smart India Hackathon (SIH) 2026 — **PS ID: SIH26120**  
**Organisation:** Oil India Limited (Baghewala Heavy Oil Field)  
**Link:** https://sih.gov.in  

## 1. Project Overview
Well operating parameters in heavy oil extraction are traditionally set from operator experience and rarely revisited, leaving significant production and equipment life on the table. This project implements a Machine Learning **Surrogate Model (Digital Twin)** paired with a **Constrained Optimizer (SLSQP)** and an **Interactive Operator Dashboard** to predict daily oil output under candidate operating settings and recommend safe, higher-yielding parameters.

## 2. Project Objectives
1. Build a digital twin that predicts output under candidate settings and recommends a parameter set with expected gain.
2. Produce a surrogate model with prediction error and a recommended setting compared against current practice.
3. Report prediction RMSE, projected gain, constraint violations. Baseline: current fixed settings. Deliver Operator dashboard with recommended parameters.

## 3. Dataset Access
* **Source:** Publicly available **Equinor Volve Field Production Dataset** (used as an open-source proxy for well-to-surface sensor and control modeling).
* **Location:** Place `well_data.csv` inside the `data/` directory (downloadable via Kaggle: *Equinor Volve Field Production Data*).

## 4. Folder Structure
```text
├── README.md          # Setup, execution instructions, and project overview
├── requirements.txt   # Required Python dependencies
├── data/              # Dataset file (well_data.csv)
├── notebooks/         # Exploratory data analysis and experiment scripts
├── src/               # Model training, baseline, evaluation, and optimizer (train_twin.py, optimizer.py)
├── app/               # Interactive Streamlit operator dashboard (dashboard.py)
├── results/           # Saved metrics (CSV), trained model (.pkl), and performance charts (.png)
├── report/            # Final CA-1 Report PDF
└── presentation/      # Final Presentation Slides (PPTX/PDF)
```

## 5. How to Install and Run

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Train Baseline & Digital Twin Models + Generate Results
```bash
python src/train_twin.py
```
This script evaluates the Linear Regression baseline against Random Forest and XGBoost surrogate models, runs 50 simulated optimization scenarios, and saves all metrics and charts into `results/`.

### Step 3: Launch the Operator Dashboard
```bash
streamlit run app/dashboard.py
```
Open the local URL shown in the terminal (default: `http://localhost:8501`) in your browser to interact with the live parameter recommender.

## 6. Group Members
* **Member 1:** [Hiba Fathima] — [12512558] — [RK3P25ORA03]
* **Member 2:** [Diniya k] — [12510830] — [RK3P25ORB53]