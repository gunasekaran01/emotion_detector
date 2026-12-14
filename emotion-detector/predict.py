
import os
import json
import pickle

import torch
import joblib
import librosa
import numpy as np

from transformers import AutoFeatureExtractor

from model_loader import load_xlsr_model


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FEATURE_EXTRACTOR_PATH = os.path.join(
    BASE_DIR, "feature_extractor"
)

CLASSIFIER_PATH = os.path.join(
    BASE_DIR, "logistic_regression.pkl"
)

LABEL_MAPPING_PATH = os.path.join(
    BASE_DIR, "label_mapping.json"
)

SAMPLE_RATE = 16000


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# LOAD FEATURE EXTRACTOR
# ============================================================

feature_extractor = AutoFeatureExtractor.from_pretrained(
    FEATURE_EXTRACTOR_PATH
)


# ============================================================
# LOAD XLSR MODEL
# ============================================================

xlsr_model = load_xlsr_model()

xlsr_model.to(device)
xlsr_model.eval()


# ============================================================
# LOAD LOGISTIC REGRESSION CLASSIFIER
# ============================================================

print("Classifier path:", CLASSIFIER_PATH)

with open(CLASSIFIER_PATH, "rb") as file:
    print("Classifier header:", file.read(10))

classifier = joblib.load(CLASSIFIER_PATH)

print("Classifier loaded successfully!")


# ============================================================
# LOAD LABEL MAPPING
# ============================================================

with open(LABEL_MAPPING_PATH, "r", encoding="utf-8") as file:

    label_mapping = json.load(file)


# ============================================================
# LABEL CONVERSION
# ============================================================

def get_label(class_index):

    # Mapping: {"ang": 0, "fea": 1, ...}
    if class_index in label_mapping:

        return label_mapping[class_index]

    # Mapping: {"0": "ang", "1": "fea", ...}
    if str(class_index) in label_mapping:

        return label_mapping[str(class_index)]

    # Mapping: {"ang": 0, "fea": 1, ...}
    for label, index in label_mapping.items():

        if index == class_index or str(index) == str(class_index):

            return label

    return str(class_index)


# ============================================================
# EXTRACT XLSR EMBEDDINGS
# ============================================================

def extract_embedding(audio_path):

    audio, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    if len(audio) == 0:
        raise ValueError("Audio file is empty.")

    inputs = feature_extractor(
        audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = xlsr_model(**inputs)

        hidden_states = outputs.last_hidden_state

        # Mean pooling
        mean_embedding = hidden_states.mean(dim=1)

        # Standard deviation pooling
        std_embedding = hidden_states.std(
            dim=1,
            unbiased=False
        )

        # Concatenate mean + standard deviation
        embedding = torch.cat(
            [mean_embedding, std_embedding],
            dim=1
        )

    embedding = embedding.cpu().numpy()

    print("Embedding shape:", embedding.shape)

    return embedding


# ============================================================
# PREDICT EMOTION
# ============================================================

def predict_emotion(audio_path):

    embedding = extract_embedding(audio_path)

    prediction = classifier.predict(embedding)

    predicted_class = get_label(prediction[0])

    # Get probabilities if supported
    if hasattr(classifier, "predict_proba"):

        probabilities = classifier.predict_proba(
            embedding
        )[0]

        classes = classifier.classes_

        probability_dict = {

            get_label(class_index): float(probability)

            for class_index, probability
            in zip(classes, probabilities)

        }

        confidence = float(
            np.max(probabilities)
        )

    else:

        probability_dict = {}

        confidence = 0.0

    return {

        "predicted_class": predicted_class,

        "confidence": confidence,

        "probabilities": probability_dict

    }


# ============================================================
# TEST AUDIO
# ============================================================

if __name__ == "__main__":

    audio_path = input(
        "\nEnter audio file path: "
    ).strip().strip('"')

    if not os.path.isfile(audio_path):

        print("\nAudio file not found!")

    else:

        result = predict_emotion(audio_path)

        print(
            "\n========== TAMIL SPEECH PREDICTION =========="
        )

        print("Audio:", audio_path)

        print(
            "Predicted Emotion:",
            result["predicted_class"]
        )

        print(
            "Confidence:",
            round(
                result["confidence"] * 100,
                2
            ),
            "%"
        )

        print("\nAll Class Probabilities:")

        for label, probability in result[
            "probabilities"
        ].items():

            print(
                f"{label}: {probability * 100:.2f}%"
            )
