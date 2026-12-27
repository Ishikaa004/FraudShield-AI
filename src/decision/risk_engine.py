
def assess_risk(fraud_probability):
    """
    Convert fraud probability into a risk level
    and recommended action.
    """

    if not 0 <= fraud_probability <= 1:
        raise ValueError(
            "Fraud probability must be between 0 and 1"
        )

    if fraud_probability < 0.30:
        risk_level = "Low"
        action = "Approve"

    elif fraud_probability < 0.70:
        risk_level = "Medium"
        action = "Review"

    else:
        risk_level = "High"
        action = "Block"

    return {
        "fraud_probability": float(fraud_probability),
        "risk_level": risk_level,
        "recommended_action": action
    }
