"""
Retrain the Tamil speech emotion classifier on everything in training_audio/.

Folder layout (folder name = class label):

    training_audio/
        normal-conv/       *.wav, *.mp3, ...
        normal-happy/
        abnormal-angry/
        abnormal-fear/
        abnormal-disgust/
        abnormal-sad/
        abnormal-surprise/

Usage:
    python train.py                 # extract embeddings, tune, evaluate, save
    python train.py --augment       # also train on noise / speed augmented copies
    python train.py --no-save       # evaluate only, do not overwrite the model

The embedding step is identical to predict.py (XLS-R, mean + std pooling,
2048 dims), so the saved logistic_regression.pkl works with predict.py as-is.
"""

import os
import json
import shutil
import argparse
from datetime import datetime

import numpy as np
import torch
import joblib
import librosa

from transformers import AutoFeatureExtractor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from model_loader import load_xlsr_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "training_audio")
FEATURE_EXTRACTOR_PATH = os.path.join(BASE_DIR, "feature_extractor")
CLASSIFIER_PATH = os.path.join(BASE_DIR, "logistic_regression.pkl")
CONFIG_PATH = os.path.join(BASE_DIR, "model_config.json")
CACHE_PATH = os.path.join(BASE_DIR, "embeddings_cache.joblib")

SAMPLE_RATE = 16000
AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")
SEED = 42


# ------------------------------------------------------------
# Data discovery
# ------------------------------------------------------------
# Only these folders are classes. Raw dumps such as data/ and meta/ are ignored
# (use organize_audio.py to sort data/ into the class folders first).
CLASS_FOLDERS = (
    "normal-conv", "normal-happy",
    "abnormal-angry", "abnormal-fear", 
    "abnormal-sad", 
)


def group_key(path):
    """Speaker id for files named like 01_03_ang.wav (-> 'spk01'); otherwise the
    file itself. Grouping by speaker keeps one voice out of both train and test,
    so the score reflects emotion recognition and not speaker recognition."""
    name = os.path.basename(path)
    first = name.split("_")[0]
    if first.isdigit() and name.count("_") >= 2:
        return f"spk{first}"
    return "file:" + os.path.relpath(path, DATA_DIR)


def find_audio_files():
    files, labels = [], []
    for label in CLASS_FOLDERS:
        class_dir = os.path.join(DATA_DIR, label)
        if not os.path.isdir(class_dir):
            continue
        for root, _, names in os.walk(class_dir):
            for name in sorted(names):
                if name.lower().endswith(AUDIO_EXTENSIONS):
                    files.append(os.path.join(root, name))
                    labels.append(label)
    return files, labels


# ------------------------------------------------------------
# Embeddings (same as predict.py)
# ------------------------------------------------------------
def load_models(device):
    extractor = AutoFeatureExtractor.from_pretrained(FEATURE_EXTRACTOR_PATH)
    model = load_xlsr_model().to(device)
    model.eval()
    return extractor, model


def embed(audio, extractor, model, device):
    inputs = extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        hidden = model(**inputs).last_hidden_state
        emb = torch.cat([hidden.mean(dim=1), hidden.std(dim=1, unbiased=False)], dim=1)
    return emb.cpu().numpy()[0]


def augmented_versions(audio, rng):
    """Light augmentations that keep the emotion intact."""
    versions = {}
    noise = rng.normal(0, 1, len(audio))
    signal_power = np.mean(audio ** 2) + 1e-10
    noise_power = signal_power / (10 ** (20 / 10))  # ~20 dB SNR
    versions["noise"] = audio + noise * np.sqrt(noise_power)
    versions["slow"] = librosa.effects.time_stretch(audio, rate=0.92)
    versions["fast"] = librosa.effects.time_stretch(audio, rate=1.08)
    return versions


def build_dataset(files, labels, augment):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    cache = joblib.load(CACHE_PATH) if os.path.isfile(CACHE_PATH) else {}
    extractor = model = None
    rng = np.random.default_rng(SEED)

    X, y, groups, is_aug = [], [], [], []

    for i, (path, label) in enumerate(zip(files, labels)):
        key_base = f"{os.path.relpath(path, DATA_DIR)}|{os.path.getmtime(path)}"
        needed = [("orig", key_base)]
        if augment:
            needed += [(t, f"{key_base}|{t}") for t in ("noise", "slow", "fast")]

        missing = [k for _, k in needed if k not in cache]
        if missing:
            if model is None:
                extractor, model = load_models(device)
            try:
                audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
                if len(audio) == 0:
                    raise ValueError("empty audio")
                audio = librosa.util.normalize(audio)
                cache[key_base] = embed(audio, extractor, model, device)
                if augment:
                    for tag, aug_audio in augmented_versions(audio, rng).items():
                        cache[f"{key_base}|{tag}"] = embed(
                            aug_audio, extractor, model, device
                        )
            except Exception as exc:
                print(f"  SKIPPED {path}: {exc}")
                continue
            joblib.dump(cache, CACHE_PATH)

        for tag, key in needed:
            X.append(cache[key])
            y.append(label)
            groups.append(group_key(path))  # same speaker / augmented copies -> same group
            is_aug.append(tag != "orig")

        if (i + 1) % 10 == 0 or i + 1 == len(files):
            print(f"  processed {i + 1}/{len(files)} files")

    return np.array(X), np.array(y), np.array(groups), np.array(is_aug)


# ------------------------------------------------------------
# Training
# ------------------------------------------------------------
def make_search(n_splits):
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

    candidates = [
        (
            "logreg",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=5000, class_weight="balanced")),
            ]),
            {"clf__C": [0.001, 0.01, 0.1, 1, 10]},
        ),
        (
            "svm_rbf",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", probability=True, class_weight="balanced",
                            random_state=SEED)),
            ]),
            {"clf__C": [1, 10, 100], "clf__gamma": ["scale", 0.0005]},
        ),
    ]
    return cv, candidates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--augment", action="store_true",
                        help="train on noise/speed augmented copies too")
    parser.add_argument("--no-save", action="store_true",
                        help="evaluate only; do not overwrite the saved model")
    args = parser.parse_args()

    if not os.path.isdir(DATA_DIR):
        raise SystemExit(f"Folder not found: {DATA_DIR}")

    files, labels = find_audio_files()
    if not files:
        raise SystemExit("No audio found in training_audio/. Add files to the class folders.")

    classes, counts = np.unique(labels, return_counts=True)
    print("\nFiles per class:")
    for c, n in zip(classes, counts):
        flag = "  <-- add more!" if n < 30 else ""
        print(f"  {c:20s} {n}{flag}")
    if len(classes) < 2:
        raise SystemExit("Need at least 2 classes with audio to train.")
    if counts.min() < 6:
        raise SystemExit("Each class needs at least 6 files for cross-validation.")

    n_groups = len({group_key(f) for f in files})
    print(f"\nSpeaker/file groups used for splitting: {n_groups}")
    if n_groups < 10:
        print("  WARNING: very few speakers - the test score will be noisy.")

    print("\nExtracting embeddings (cached after the first run)...")
    X, y, groups, is_aug = build_dataset(files, labels, args.augment)

    # Hold out ~20% of FILES as an untouched test set.
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(outer.split(X, y, groups))
    test_idx = test_idx[~is_aug[test_idx]]  # evaluate on real recordings only

    X_train, y_train, g_train = X[train_idx], y[train_idx], groups[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    n_splits = int(max(2, min(5, np.unique(y_train, return_counts=True)[1].min())))
    cv, candidates = make_search(n_splits)

    best = None
    print("\nTuning models with grouped cross-validation (macro F1)...")
    for name, pipe, grid in candidates:
        search = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=-1)
        search.fit(X_train, y_train, groups=g_train)
        print(f"  {name:8s} best CV macro-F1 = {search.best_score_:.4f}  {search.best_params_}")
        if best is None or search.best_score_ > best[1].best_score_:
            best = (name, search)

    best_name, best_search = best
    model = best_search.best_estimator_

    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred, average="macro")

    print(f"\n=== Held-out test ({len(y_test)} files), model: {best_name} ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Macro F1 : {f1:.4f}\n")
    print(classification_report(y_test, pred, zero_division=0))
    print("Confusion matrix (rows = true, cols = predicted):")
    print("classes:", list(model.classes_))
    print(confusion_matrix(y_test, pred, labels=model.classes_))

    if args.no_save:
        print("\n--no-save set: model not written.")
        return

    # Refit the winning configuration on ALL data for the final model.
    final = Pipeline(model.steps)
    final.set_params(**best_search.best_params_)
    final.fit(X, y)

    if os.path.isfile(CLASSIFIER_PATH):
        backup = CLASSIFIER_PATH.replace(
            ".pkl", f"_backup_{datetime.now():%Y%m%d_%H%M%S}.pkl")
        shutil.copy2(CLASSIFIER_PATH, backup)
        print(f"\nBacked up old classifier -> {os.path.basename(backup)}")

    joblib.dump(final, CLASSIFIER_PATH)

    config = {}
    if os.path.isfile(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            config = json.load(f)
    config.update({
        "classifier": f"{best_name} (StandardScaler + {type(final.named_steps['clf']).__name__})",
        "classifier_params": {k: str(v) for k, v in best_search.best_params_.items()},
        "classes": [str(c) for c in final.classes_],
        "test_accuracy": round(float(acc), 4),
        "test_macro_f1": round(float(f1), 4),
        "training_files": int(len(files)),
        "augmentation": bool(args.augment),
        "trained_on": datetime.now().strftime("%Y-%m-%d %H:%M"),
    })
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    print("Saved logistic_regression.pkl and updated model_config.json")
    print("Test it with:  python predict.py")


if __name__ == "__main__":
    main()
