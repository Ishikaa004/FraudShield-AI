
from src.data.load_data import load_raw_data
from src.features.preprocessing import preprocess_data
from src.models.train import build_models, train_model
from src.models.save_model import save_model
from src.evaluation.metrics import evaluate_model


def main():

    # Step 1: Load original dataset
    print("Loading dataset...")
    data = load_raw_data()

    # Step 2: Preprocess dataset
    print("\nPreprocessing dataset...")

    X_train, X_test, y_train, y_test, scaler = preprocess_data(data)

    # Step 3: Build models
    print("\nBuilding models...")
    models = build_models()

    # Store trained models and evaluation results
    trained_models = {}
    results = {}

    # Step 4: Train, save, and evaluate each model
    for name, model in models.items():

        print("\n" + "=" * 50)
        print(f"Training {name}...")
        print("=" * 50)

        # Train model
        trained_model = train_model(
            model,
            X_train,
            y_train
        )

        trained_models[name] = trained_model

        print(f"\n{name} training completed!")

        # Save trained model
        model_filename = name.lower().replace(" ", "_")

        save_model(
            trained_model,
            model_filename
        )

        # Evaluate model
        print(f"\nEvaluating {name}...")

        model_results = evaluate_model(
            trained_model,
            X_test,
            y_test
        )

        results[name] = model_results

    # Step 5: Display final comparison
    print("\n" + "=" * 50)
    print("FINAL MODEL COMPARISON")
    print("=" * 50)

    for name, metrics in results.items():

        print(f"\n{name}")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

    print("\nAll models trained, saved, and evaluated successfully!")

    return trained_models, results, X_test, y_test


if __name__ == "__main__":
    main()
