
import matplotlib.pyplot as plt

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]
REPORTS_DIR = BASE_DIR / "reports"


def plot_shap_explanation(explanation):
    """
    Plot the top 10 features by absolute SHAP value.
    """

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Select top 10 features
    top_features = explanation.head(10).copy()

    # Sort for horizontal bar chart
    top_features = top_features.sort_values(
        by="SHAP_Value"
    )

    plt.figure(figsize=(10, 6))

    plt.barh(
        top_features["Feature"],
        top_features["SHAP_Value"]
    )

    plt.xlabel("SHAP Value")
    plt.ylabel("Features")
    plt.title("Top 10 Features Influencing Fraud Prediction")

    plt.axvline(
        x=0,
        linestyle="--",
        linewidth=1
    )

    plt.tight_layout()

    output_path = (
        REPORTS_DIR / "shap_explanation.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print(f"SHAP plot saved at: {output_path}")
