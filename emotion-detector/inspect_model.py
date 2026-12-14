import joblib

MODEL_PATH = "logistic_regression.pkl"

classifier = joblib.load(MODEL_PATH)

print("\n--- MODEL DETAILS ---")
print("Model:", type(classifier))
print("Classes:", classifier.classes_)
print("Input features:", classifier.n_features_in_)

print("\n--- PIPELINE STEPS ---")

if hasattr(classifier, "named_steps"):
    for name, step in classifier.named_steps.items():
        print(f"\nStep name: {name}")
        print("Step type:", type(step))

        if hasattr(step, "n_features_in_"):
            print("Step input features:", step.n_features_in_)

        if hasattr(step, "get_params"):
            print("Parameters:", step.get_params())