
import joblib
import pandas as pd

from pathlib import Path
from sklearn.ensemble import IsolationForest


BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "models"


def train_anomaly_detector(
    X_train,
    contamination=0.01,
    random_state=42
):
    """
    Train an Isolation Forest anomaly detector.

    X_train:
        Training features. Should be preprocessed
        using the same steps as the fraud classifier.

    contamination:
        Expected proportion of anomalies.
        This is an initial setting, not the actual
        fraud percentage.
    """

    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1
    )

    model.fit(X_train)

    return model


def save_anomaly_detector(model):
    """Save the trained Isolation Forest model."""

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = (
        MODEL_DIR / "isolation_forest.pkl"
    )

    joblib.dump(model, model_path)

    print(f"Anomaly detector saved: {model_path}")

    return model_path


def load_anomaly_detector():
    """Load the saved Isolation Forest model."""

    model_path = (
        MODEL_DIR / "isolation_forest.pkl"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Anomaly detector not found: {model_path}"
        )

    return joblib.load(model_path)


def detect_anomaly(transaction):
    """
    Detect whether a transaction is anomalous.

    transaction:
        Dictionary containing the 30 preprocessed
        transaction features.
    """

    model = load_anomaly_detector()

    transaction_df = pd.DataFrame(
        [transaction]
    )

    prediction = model.predict(
        transaction_df
    )[0]

    anomaly_score = model.decision_function(
        transaction_df
    )[0]

    if prediction == -1:
        result = "Anomaly"
    else:
        result = "Normal"

    return {
        "anomaly_prediction": int(prediction),
        "anomaly_result": result,
        "anomaly_score": float(anomaly_score)
    }
