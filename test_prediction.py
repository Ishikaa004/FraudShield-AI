
import pandas as pd

from src.models.predict import predict_transaction


# Load raw transaction data
data = pd.read_csv("data/raw/creditcard.csv")

# Select one transaction and remove the target label
transaction = data.drop(columns=["Class"]).iloc[0].to_dict()

# Predict using raw transaction values
result = predict_transaction(transaction)

print("\nPrediction Result:")
print(result)
