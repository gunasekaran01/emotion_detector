"""
Loads the XLS-R model used by predict.py and train.py.

The weights (~1.2 GB) are not stored in Git (see .gitignore), so on a fresh
copy of the project they are downloaded from Hugging Face on the first run and
saved into xlsr_model/. Later runs load them from that folder, offline.
"""

import os

from transformers import AutoModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
XLSR_MODEL_PATH = os.path.join(BASE_DIR, "xlsr_model")
XLSR_HUB_ID = "facebook/wav2vec2-xls-r-300m"
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def load_xlsr_model():
    has_weights = any(
        os.path.isfile(os.path.join(XLSR_MODEL_PATH, name))
        for name in WEIGHT_FILES
    )

    if has_weights:
        return AutoModel.from_pretrained(XLSR_MODEL_PATH)

    print(f"xlsr_model/ not found. Downloading {XLSR_HUB_ID} (about 1.2 GB, first run only)...")
    model = AutoModel.from_pretrained(XLSR_HUB_ID)
    model.save_pretrained(XLSR_MODEL_PATH)
    print("Saved to", XLSR_MODEL_PATH)
    return model
