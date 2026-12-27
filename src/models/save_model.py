import joblib
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "models"


def save_model(model, model_name):
    """Save a trained model to the models directory."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / f"{model_name}.pkl"

    joblib.dump(model, model_path)

    print(f"Model saved: {model_path}")

    return model_path