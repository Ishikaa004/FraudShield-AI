
import pytest

from src.decision.risk_engine import assess_risk


def test_low_risk():
    result = assess_risk(0.05)

    assert result["risk_level"] == "Low"
    assert result["recommended_action"] == "Approve"


def test_medium_risk():
    result = assess_risk(0.45)

    assert result["risk_level"] == "Medium"
    assert result["recommended_action"] == "Review"


def test_high_risk():
    result = assess_risk(0.90)

    assert result["risk_level"] == "High"
    assert result["recommended_action"] == "Block"


def test_invalid_probability():
    with pytest.raises(ValueError):
        assess_risk(1.5)
