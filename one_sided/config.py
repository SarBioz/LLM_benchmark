# config.py
"""Central configuration for the one-sided benchmark pipeline.
One-sided = transformer embeddings only (no raw-text linguistic features).
Change a setting here and it applies to every model."""

import os

# --- Reproducibility ---
SEED = 42

# --- Data ---
DATA_DIR = "/Users/sajjadilab/Desktop/adrc/ADRC Audio+Text by 1st Language/Manually Checked Text (AD)"
# For Windows (update path as needed):
# DATA_DIR = r"D:\path\to\your\data"

MAX_ROWS = None  # Set to None to use all data, or a number to limit

# --- Splits (participant-level) ---
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

# --- Feature extraction ---
MAX_LENGTH = 512
OVERLAP_TOKENS = 64

# ── Pooling methods to compare ──────────────────────────────────────────────
# List the methods you want to run. Each model will be evaluated with each.
#   "mean" : masked mean-pool over all tokens (current standard)
#   "cls"  : take only the [CLS] token embedding (first token)
#
# To keep only one, just leave one entry in the list:
#   POOLING_METHODS = ["mean"]
#   POOLING_METHODS = ["cls"]
# ─────────────────────────────────────────────────────────────────────────────
POOLING_METHODS = ["mean", "cls"]

# --- Classifier (same for all models and pooling methods) ---
CLASSIFIER = "logreg"  # "logreg" | "linear_svm" | "mlp"

# --- Output ---
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "results")
FEATURES_DIR = os.path.join(OUTPUT_DIR, "features")
SAVE_FEATURES = True
