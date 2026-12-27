# FraudShieldAI

**An Intelligent Credit Card Fraud Detection and Risk Assessment System**

FraudShieldAI is a machine learning-based fraud detection platform designed to identify suspicious credit card transactions using supervised learning, anomaly detection, and explainable AI.

The system combines XGBoost and Isolation Forest to evaluate transactions, estimate fraud probability, classify risk levels, and recommend appropriate actions.

## Key Features

- **Fraud Detection:** Uses XGBoost to predict fraudulent transactions.
- **Anomaly Detection:** Uses Isolation Forest to identify unusual transaction patterns.
- **Risk Assessment:** Categorizes transactions into Low, Medium, and High risk.
- **Automated Decision Engine:** Recommends Approve, Review, or Block actions.
- **Explainable AI:** Integrates SHAP for understanding feature contributions.
- **Interactive Dashboard:** Streamlit-based interface with separate Overview, Analytics, and Transaction Analysis pages.
- **REST API:** FastAPI backend for real-time transaction predictions.
- **Imbalanced Data Handling:** Uses SMOTE during model training.

## System Architecture

```text
             Credit Card Dataset
                     |
                     v
             Data Preprocessing
                     |
                     v
             Feature Engineering
                     |
              +------+------+
              |             |
              v             v
           XGBoost     Isolation Forest
              |             |
              v             v
        Fraud Probability  Anomaly Result
              |             |
              +------+------+
                     |
                     v
               Risk Engine
                     |
                     v
             Risk Classification
                     |
                     v
             Decision Recommendation
                     |
              +------+------+
              |             |
              v             v
           FastAPI       SHAP
              |
              v
        Streamlit Dashboard
```

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | XGBoost, Scikit-learn |
| Imbalanced Learning | SMOTE |
| Anomaly Detection | Isolation Forest |
| Explainable AI | SHAP |
| Backend | FastAPI |
| Frontend | Streamlit |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly |
| API Communication | Requests |

## Machine Learning Models

### 1. XGBoost

Used as the primary supervised learning model to classify transactions and estimate fraud probability.

### 2. Isolation Forest

An unsupervised anomaly detection algorithm that identifies unusual transaction patterns.

### 3. SHAP

Used to explain model predictions by estimating how individual features contribute to the prediction.

## Model Evaluation

The following are recorded results from the SMOTE-based model experiments.

| Model | Precision | Recall | F1 Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.0530 | 0.8737 | 0.1000 | 0.9619 | 0.6769 |
| Random Forest | 0.9114 | 0.7579 | 0.8276 | 0.9662 | 0.8040 |
| XGBoost | 0.2548 | 0.8316 | 0.3901 | 0.9751 | 0.7905 |

**Note:** These are experimental model comparison results. The deployed prediction pipeline and its model configuration should be considered separately from this comparison table.

## Dataset

The project uses a credit card fraud detection dataset containing:

- Total transactions: 284,807
- Legitimate transactions: 284,315
- Fraudulent transactions: 492
- Input features: 30
- Target variable: `Class`

The dataset is highly imbalanced, making precision, recall, F1-score, and PR-AUC important evaluation metrics.

Dataset source: [Credit Card Fraud Detection – Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Download the dataset and place `creditcard.csv` inside:

```text
data/raw/creditcard.csv
```

## Project Structure

```text
FraudShieldAI/
│
├── backend/
│   └── main.py
│
├── frontend/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   └── creditcard.csv
│   └── processed/
│
├── models/
│
├── notebooks/
│
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── explainability/
│   ├── decision/
│   └── evaluation/
│
├── tests/
│
├── run_training.py
├── predict.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/FraudShieldAI.git
cd FraudShieldAI
```

### 2. Create a Virtual Environment

```bash
python -m venv fraud_env
```

Activate it on Windows:

```powershell
.\fraud_env\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

If Plotly is not included in your requirements:

```bash
pip install plotly
```

### 4. Add the Dataset

Place the downloaded `creditcard.csv` file inside:

```text
data/raw/
```

### 5. Train the Models

```bash
python run_training.py
```

Ensure the trained model files are saved in the expected `models/` directory.

## Running the Application

FraudShieldAI has two components: FastAPI backend and Streamlit frontend.

### Step 1: Start the Backend

Open the first terminal:

```bash
python -m uvicorn backend.main:app --reload
```

Backend URL:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### Step 2: Start the Frontend

Open another terminal and activate the virtual environment.

```bash
streamlit run frontend/app.py
```

The Streamlit dashboard will open in your browser.

## Dashboard Pages

### 1. Overview

Provides:
- Total transaction count
- Legitimate and fraudulent transaction statistics
- Dataset class distribution
- Detection architecture overview

### 2. Analytics

Provides:
- Transaction amount distribution
- Transaction time distribution
- Model performance comparison
- ROC-AUC and PR-AUC comparison

### 3. Transaction Analysis

Allows users to:
- Select a sample transaction
- Edit transaction features
- Submit transactions for prediction
- View fraud probability
- View risk classification
- View anomaly detection results
- Receive recommended actions

## Risk Assessment and Decision Engine

The risk engine uses fraud probability thresholds to categorize transactions.

| Fraud Probability | Risk Level |
|---|---|
| Below 0.30 | Low |
| 0.30 to below 0.70 | Medium |
| 0.70 and above | High |

Possible recommendations:

| Risk Assessment | Recommended Action |
|---|---|
| Low risk | Approve |
| Medium risk | Review |
| High risk | Block |

Anomaly detection can escalate an otherwise approved transaction to manual review. An anomaly flag alone does not automatically block a transaction.

**Note:** These are configurable demonstration thresholds, not production banking policies.

## API Usage

The backend exposes a prediction endpoint:

```text
POST /api/v1/predict
```

Example request structure:

```json
{
  "transaction": {
    "Time": 10000,
    "Amount": 150.0,
    "V1": 0.1,
    "V2": -0.2
  }
}
```

Include all required transaction features expected by the backend.

The API returns information such as:

- Prediction
- Fraud probability
- Risk level
- Recommended action
- Anomaly detection result

## Testing

Run the risk engine tests using:

```bash
pytest tests/test_risk_engine.py -v
```

## Future Improvements

- Add detailed SHAP feature-importance visualizations.
- Implement individual transaction explanations.
- Add historical transaction monitoring.
- Improve model evaluation and threshold optimization.
- Add user authentication and role-based access.
- Deploy the application to a cloud platform.
- Add real-time transaction monitoring and alerts.

## Disclaimer

FraudShieldAI is an educational and portfolio project developed for machine learning experimentation and demonstration. It is not a production-ready financial fraud prevention system.

## Author

Developed as a machine learning and AI portfolio project.

**FraudShieldAI — Intelligent Fraud Detection and Risk Assessment.**#   F r a u d S h i e l d - A I  
 