
from src.data.load_data import load_raw_data
from src.features.preprocessing import preprocess_data

# Load original dataset
data = load_raw_data()

# Run preprocessing
X_train, X_test, y_train, y_test, scaler = preprocess_data(data)

# Display results
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

print("\nScaler:", scaler)
