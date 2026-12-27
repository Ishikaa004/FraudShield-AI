
import joblib
import pandas as pd
from pathlib import Path

from src.models.anomaly_detector import detect_anomaly
from src.decision.combined_engine import assess_combined_risk


BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "models"
TRAIN_PATH = BASE_DIR / "data" / "processed" / "train.csv"
SCALER_PATH = MODEL_DIR / "scaler.pkl"

COLUMNS_TO_SCALE = ["Time", "Amount"]


def load_model(model_name="xgboost"):
    model_path = MODEL_DIR / f"{model_name}.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    return joblib.load(model_path)


def preprocess_transaction(transaction):
    """
    Prepare one RAW transaction using the same scaler
    and feature order used during model training.
    """

    # Get the exact feature order used during training
    train_columns = pd.read_csv(TRAIN_PATH, nrows=0).columns.tolist()
    feature_columns = [
        column for column in train_columns
        if column != "Class"
    ]

    # Check that all required features are provided
    missing_features = [
        feature for feature in feature_columns
        if feature not in transaction
    ]

    if missing_features:
        raise ValueError(
            f"Missing transaction features: {missing_features}"
        )

    # Arrange features in training order
    transaction_df = pd.DataFrame(
        [transaction],
        columns=feature_columns
    )

    # Load the scaler fitted during training
    if not SCALER_PATH.exists():
        raise FileNotFoundError(
            f"Scaler file not found: {SCALER_PATH}"
        )

    scaler = joblib.load(SCALER_PATH)

    # Scale only Time and Amount
    transaction_df[COLUMNS_TO_SCALE] = scaler.transform(
        transaction_df[COLUMNS_TO_SCALE]
    )

    return transaction_df


def predict_transaction(transaction, model_name="xgboost"):
    # Preprocess raw transaction
    transaction_df = preprocess_transaction(transaction)

    # Load supervised model
    model = load_model(model_name)

    # Predict fraud class and probability
    prediction = model.predict(transaction_df)[0]
    fraud_probability = model.predict_proba(transaction_df)[0][1]

    # Isolation Forest receives the same processed features
    processed_transaction = transaction_df.iloc[0].to_dict()
    anomaly_result = detect_anomaly(processed_transaction)

    # Combine both model outputs
    risk_assessment = assess_combined_risk(
        fraud_probability,
        anomaly_result["anomaly_prediction"]
    )

    return {
        "prediction": int(prediction),
        "result": (
            "Fraudulent" if prediction == 1 else "Legitimate"
        ),
        **risk_assessment
    }
