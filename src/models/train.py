
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier


def build_models():

    # Logistic Regression
    logistic_model = Pipeline([
        ("smote", SMOTE(random_state=42)),
        ("model", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])

    # Random Forest
    random_forest_model = Pipeline([
        ("smote", SMOTE(random_state=42)),
        ("model", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ))
    ])

    # XGBoost
    xgboost_model = Pipeline([
        ("smote", SMOTE(random_state=42)),
        ("model", XGBClassifier(
            n_estimators=100,
            random_state=42,
            eval_metric="logloss",
            n_jobs=-1
        ))
    ])

    models = {
        "Logistic Regression": logistic_model,
        "Random Forest": random_forest_model,
        "XGBoost": xgboost_model
    }

    return models


def train_model(model, X_train, y_train):

    model.fit(X_train, y_train)

    return model
