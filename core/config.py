"""
Single source of truth for the Alzheimer binary classification pipeline.
All paths and hyperparameters are defined here.
"""
import os

# Image and training
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 30  # Increased total epochs for better training
SEED = 42

# Data
DATA_DIR = "dataset"
CLASS_NAMES = ["NonDemented", "MildDemented"]
LABEL_MAP = {"NonDemented": 0, "MildDemented": 1}
POSITIVE_CLASS = "MildDemented"
NEGATIVE_CLASS = "NonDemented"

# Output paths
MODEL_PATH = "artifacts/model.h5"
METRICS_PATH = "artifacts/metrics.json"
PLOTS_DIR = "artifacts/plots"

# Transfer learning (model.py)
BASE_MODEL_NAME = "EfficientNetB0"  # or "MobileNetV2"
LEARNING_RATE = 1e-3  # Increased learning rate significantly for faster learning
FINE_TUNE_LAST_N_LAYERS = 0  # 0 = head only; set > 0 to unfreeze last N layers

# Two-phase training (train.py)
PHASE1_EPOCHS = 15  # More head-only epochs for better learning
FINE_TUNE_LAYERS = 30  # number of last base layers to unfreeze in phase 2
PHASE2_LEARNING_RATE = 1e-5


def ensure_artifacts_dirs():
    """Create artifacts/ and artifacts/plots/ if they do not exist."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
