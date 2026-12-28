
import pandas as pd
import requests
from pathlib import Path

# Dataset path
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "raw" / "creditcard.csv"

# API endpoint
URL = "http://127.0.0.1:8000/api/v1/predict"

# Load dataset
data = pd.read_csv(DATA_PATH)


def check_transaction(label, row):
    transaction = row.drop(labels=["Class"]).to_dict()

    response = requests.post(
        URL,
        json={"transaction": transaction},
        timeout=30
    )

    print(f"\n--- {label} Transaction ---")
    print("Status Code:", response.status_code)
    print("Response:", response.json())

    assert response.status_code == 200

    result = response.json()

    assert "prediction" in result
    assert "result" in result
    assert "fraud_probability" in result
    assert "risk_level" in result
    assert "recommended_action" in result
    assert "anomaly_result" in result

    return result


def test_legitimate_transaction():
    legitimate_row = data[data["Class"] == 0].iloc[0]

    result = check_transaction("Legitimate", legitimate_row)

    assert result["prediction"] == 0


def test_fraudulent_transaction():
    fraud_row = data[data["Class"] == 1].iloc[0]

    result = check_transaction("Fraud", fraud_row)

    assert result["prediction"] == 1
