import os

path = "logistic_regression.pkl"

print("File size:", os.path.getsize(path), "bytes")

with open(path, "rb") as f:
    data = f.read(100)

print("First bytes:", data)
print("Readable content:", repr(data))