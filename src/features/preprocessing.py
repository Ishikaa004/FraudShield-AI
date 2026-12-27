
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

SCALER_PATH = MODEL_DIR / "scaler.pkl"


def preprocess_data(data):
    """
    Clean data, split features and target,
    and scale Time and Amount.
    """

    # Remove exact duplicate rows
    data = data.drop_duplicates().copy()

    # Separate features and target
    X = data.drop("Class", axis=1)
    y = data["Class"]

    # Split the dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Scale only Time and Amount
    scaler = StandardScaler()

    columns_to_scale = ["Time", "Amount"]

    X_train[columns_to_scale] = scaler.fit_transform(
        X_train[columns_to_scale]
    )

    X_test[columns_to_scale] = scaler.transform(
        X_test[columns_to_scale]
    )

    # Create folders if they don't exist
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Save scaler
    joblib.dump(scaler, SCALER_PATH)

    # Combine features and target before saving
    train_data = X_train.copy()
    train_data["Class"] = y_train

    test_data = X_test.copy()
    test_data["Class"] = y_test

    # Save processed datasets
    train_data.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test_data.to_csv(PROCESSED_DIR / "test.csv", index=False)

    return X_train, X_test, y_train, y_test, scaler
