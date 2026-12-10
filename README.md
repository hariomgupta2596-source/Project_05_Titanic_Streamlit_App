# Project 05: Titanic AI — Streamlit Survival Predictor

An interactive multi-page **Streamlit** web application powered by a trained **Decision Tree Classifier** (`model.joblib`) from Project 04 to predict Titanic passenger survival and inspect model performance metrics.

## Features

- **Survival Predictor (`app.py`):**
  - Interactive sidebar form for passenger inputs:
    - Passenger Class (`1st`, `2nd`, `3rd` Class)
    - Gender (`Female` / `Male`)
    - Passenger Age (`1–80`)
    - Ticket Fare (`0–500`)
  - Real-time binary survival prediction (`Passenger Survived` / `Passenger Did Not Survive`) and estimated survival probability bar.
  - Expandable preview of the encoded model input DataFrame (`pclass`, `sex`, `age`, `fare`).
- **Model Performance Page (`pages/2_Model_Performance.py`):**
  - Reference test accuracy (`79.7%`) vs. majority-class baseline (`59.4%`, `+20.3 pp` improvement) from Project 04 (`143` test records).
  - Confusion matrix heatmap (`[[72, 13], [16, 42]]`).
  - Live feature importance bar chart and table computed directly from `model.joblib`.

## Tech Stack

- Python
- Streamlit
- Scikit-Learn
- Pandas
- Joblib
- Matplotlib
- Seaborn

## Repository Contents

- `app.py` — Main Streamlit Survival Predictor page
- `pages/2_Model_Performance.py` — Model evaluation, confusion matrix, and feature importance page
- `model.joblib` — Pre-trained Decision Tree Classifier
- `features.joblib` — Saved input feature order (`["pclass", "sex", "age", "fare"]`)
- `requirements.txt` — Python dependencies

## Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/hariomgupta2596-source/Project_05_Titanic_Streamlit_App.git
   cd Project_05_Titanic_Streamlit_App
   ```
2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
