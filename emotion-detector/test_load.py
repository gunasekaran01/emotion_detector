import pickle
import joblib
import os

path = os.path.abspath("logistic_regression.pkl")

print("Path:", path)

# Test Pickle
try:
    with open(path, "rb") as file:
        model = pickle.load(file)

    print("Pickle loading successful!")
    print(model)

except Exception as e:
    print("Pickle error:", repr(e))


# Test Joblib
try:
    model = joblib.load(path)

    print("\nJoblib loading successful!")
    print(model)

except Exception as e:
    print("Joblib error:", repr(e))