
import pandas as pd

from src.models.anomaly_detector import (
    train_anomaly_detector,
    save_anomaly_detector
)


# 1. Load training dataset
train_path = "data/processed/train.csv"

train_data = pd.read_csv(train_path)

print("Training dataset loaded")
print("Dataset shape:", train_data.shape)


# 2. Separate legitimate transactions
normal_data = train_data[
    train_data["Class"] == 0
].copy()

print("\nLegitimate transactions:")
print(normal_data.shape)


# 3. Separate features from target
X_normal = normal_data.drop(
    columns=["Class"]
)

print("\nFeatures used:", X_normal.shape[1])


# 4. Train Isolation Forest
print("\nTraining Isolation Forest...")

model = train_anomaly_detector(
    X_normal,
    contamination=0.01,
    random_state=42
)


# 5. Save trained model
save_anomaly_detector(model)

print("\nIsolation Forest training completed!")
