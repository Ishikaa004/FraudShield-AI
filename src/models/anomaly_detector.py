
import joblib
import pandas as pd

from pathlib import Path
from sklearn.ensemble import IsolationForest


BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "models"

FEATURE_COLUMNS = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount"
]


def train_anomaly_detector(
    X_train,
    contamination=0.01,
    random_state=42
):
    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1
    )

    model.fit(X_train)

    return model


def save_anomaly_detector(model):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = MODEL_DIR / "isolation_forest.pkl"

    joblib.dump(model, model_path)

    print(f"Anomaly detector saved: {model_path}")

    return model_path


def load_anomaly_detector():

    model_path = MODEL_DIR / "isolation_forest.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Anomaly detector not found: {model_path}"
        )

    return joblib.load(model_path)


def detect_anomaly(transaction):

    model = load_anomaly_detector()

    missing_features = [
        feature for feature in FEATURE_COLUMNS
        if feature not in transaction
    ]

    if missing_features:
        raise ValueError(
            f"Missing anomaly detection features: {missing_features}"
        )

    transaction_df = pd.DataFrame(
        [[transaction[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
    )

    prediction = model.predict(transaction_df)[0]

    anomaly_score = model.decision_function(
        transaction_df
    )[0]

    result = "Anomaly" if prediction == -1 else "Normal"

    return {
        "anomaly_prediction": int(prediction),
        "anomaly_result": result,
        "anomaly_score": float(anomaly_score)
    }
