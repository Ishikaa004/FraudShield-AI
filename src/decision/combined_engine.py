
from src.decision.risk_engine import assess_risk


def assess_combined_risk(fraud_probability, anomaly_prediction):
    """
    Combine supervised fraud probability with anomaly detection.

    anomaly_prediction:
        -1 = Anomaly
         1 = Normal
    """

    # First, assess risk using the fraud probability
    risk = assess_risk(fraud_probability)

    risk_level = risk["risk_level"]
    recommended_action = risk["recommended_action"]

    # If an unusual transaction was detected,
    # do not automatically block it.
    if anomaly_prediction == -1:

        if recommended_action == "Approve":
            risk_level = "Medium"
            recommended_action = "Review"

    if anomaly_prediction not in [-1, 1]:
        raise ValueError("anomaly_prediction must be -1 or 1")

    return {
        "fraud_probability": float(fraud_probability),
        "risk_level": risk_level,
        "recommended_action": recommended_action,
        "anomaly_result": (
            "Anomaly" if anomaly_prediction == -1 else "Normal"
        )
    }
