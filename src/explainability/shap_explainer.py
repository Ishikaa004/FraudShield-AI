
import joblib
import pandas as pd
import shap

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def load_xgboost_model():
    """Load the saved XGBoost pipeline."""

    model_path = MODEL_DIR / "xgboost.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    pipeline = joblib.load(model_path)

    # Extract XGBoost estimator from the pipeline
    xgboost_model = pipeline.named_steps["model"]

    return xgboost_model


def load_background_data(sample_size=100):
    """Load a small sample of training features."""

    train_path = (
        PROCESSED_DIR / "train.csv"
    )

    if not train_path.exists():
        raise FileNotFoundError(
            f"Training data not found: {train_path}"
        )

    train_data = pd.read_csv(train_path)

    # Remove target column
    X_train = train_data.drop("Class", axis=1)

    # Select a small background sample
    background_data = X_train.sample(
        n=min(sample_size, len(X_train)),
        random_state=42
    )

    return background_data


def explain_transaction(transaction):
    """
    Explain one transaction using SHAP.

    transaction should contain the 30 model features.
    Features must be scaled in the same way as training.
    """

    # Load trained XGBoost estimator
    model = load_xgboost_model()

    # Load background dataset
    background_data = load_background_data()

    # Convert transaction into DataFrame
    transaction_df = pd.DataFrame([transaction])

    # Ensure feature order matches training data
    transaction_df = transaction_df[
        background_data.columns
    ]

    # Create SHAP explainer
    explainer = shap.TreeExplainer(model)

    # Calculate SHAP values
    shap_values = explainer(
        transaction_df
    )

    # Get contributions for this transaction
    contributions = shap_values.values[0]

    # Create feature contribution table
    explanation = pd.DataFrame({
        "Feature": transaction_df.columns,
        "SHAP_Value": contributions
    })

    # Sort by strongest contribution
    explanation["Absolute_SHAP"] = (
        explanation["SHAP_Value"].abs()
    )

    explanation = explanation.sort_values(
        by="Absolute_SHAP",
        ascending=False
    )

    return explanation[
        ["Feature", "SHAP_Value"]
    ].reset_index(drop=True)
