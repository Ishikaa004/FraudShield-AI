
import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

from src.models.anomaly_detector import (
    load_anomaly_detector
)


# 1. Load test dataset
test_data = pd.read_csv(
    "data/processed/test.csv"
)

X_test = test_data.drop(
    columns=["Class"]
)

y_test = test_data["Class"]


# 2. Load trained anomaly detector
model = load_anomaly_detector()


# 3. Predict anomalies
anomaly_predictions = model.predict(X_test)

# Isolation Forest:
# -1 means anomaly
#  1 means normal

# Convert predictions to fraud-style labels
y_pred = (anomaly_predictions == -1).astype(int)


# 4. Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# 5. Display classification report
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Legitimate",
            "Fraud"
        ],
        zero_division=0
    )
)
