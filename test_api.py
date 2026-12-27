
import pandas as pd
import requests

data = pd.read_csv("data/raw/creditcard.csv")
url = "http://127.0.0.1:8000/api/v1/predict"


def test_transaction(label, row):
    transaction = row.drop(labels=["Class"]).to_dict()

    response = requests.post(
        url,
        json={"transaction": transaction}
    )

    print(f"\n--- {label} Transaction ---")
    print("Status Code:", response.status_code)
    print("Response:", response.json())


legitimate_row = data[data["Class"] == 0].iloc[0]
fraud_row = data[data["Class"] == 1].iloc[0]

test_transaction("Legitimate", legitimate_row)
test_transaction("Fraud", fraud_row)
