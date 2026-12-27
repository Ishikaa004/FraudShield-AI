
import pandas as pd

from src.explainability.shap_explainer import (
    explain_transaction
)

from src.explainability.visualize_shap import (
    plot_shap_explanation
)


# Load test dataset
test_path = "data/processed/test.csv"

test_data = pd.read_csv(test_path)

# Select one transaction
transaction = test_data.drop(
    columns=["Class"]
).iloc[0].to_dict()

# Generate SHAP explanation
explanation = explain_transaction(transaction)

# Display top 10 influential features
print("\nTop 10 features influencing the prediction:")
print(explanation.head(10).to_string(index=False))

# Generate SHAP visualization
plot_shap_explanation(explanation)
