# Heart-Disease-Prediction-

A machine learning web application built with **Streamlit** and **scikit-learn** that predicts the likelihood of heart disease from patient clinical parameters.

## Features

- Interactive Streamlit form for entering 11 clinical parameters:
  - **Age**, **Sex**, **Chest Pain Type** (`ATA`, `NAP`, `ASY`, `TA`)
  - **Resting Blood Pressure**, **Cholesterol**, **Fasting Blood Sugar (> 120 mg/dl)**
  - **Resting ECG** (`Normal`, `ST`, `LVH`), **Max Heart Rate**, **Exercise-Induced Angina**
  - **Oldpeak (ST Depression)**, **ST Slope** (`Up`, `Flat`, `Down`)
- Preprocesses and scales inputs using the saved `StandardScaler` (`scaler.pkl`) and feature schema (`columns.pkl`).
- Predicts heart disease risk (`High Risk` / `Low Risk`) along with the predicted probability using the trained Logistic Regression model (`LR_Heart.pkl`).

## Project Structure

```text
.
├── app.py              # Streamlit web application
├── project2.ipynb      # Data exploration, preprocessing, and model training notebook
├── heart.csv           # Heart disease dataset (918 records)
├── LR_Heart.pkl        # Trained Logistic Regression model
├── scaler.pkl          # Saved feature scaler
├── columns.pkl         # Expected feature column order
├── requirements.txt    # Python dependencies
└── README.md
```

## Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/7even-07/Heart-Disease-Prediction-.git
   cd Heart-Disease-Prediction-
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit app**
   ```bash
   streamlit run app.py
   ```

## Disclaimer

This application is for educational and informational purposes only and should not be used as a substitute for professional medical advice, diagnosis, or treatment.
