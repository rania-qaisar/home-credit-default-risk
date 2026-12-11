"""Central configuration for the Home Credit Default Risk project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ART_DIR = ROOT / "artifacts"          # cached splits / models (git-ignored)
FIG_DIR = ROOT / "reports" / "figures"
TAB_DIR = ROOT / "reports" / "tables"
for _d in (ART_DIR, FIG_DIR, TAB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET = "TARGET"
ID_COL = "SK_ID_CURR"

# Shapes promised by the assignment's "Dataset Files & Scale" table
EXPECTED_SHAPES = {
    "application_train.csv": (307_511, 122),
    "application_test.csv": (48_744, 121),
}

# Split: 70 % train / 15 % validation / 15 % held-out test (stratified)
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# Missing-value policy
MISSING_DROP_THRESHOLD = 0.60     # numeric/categorical columns above this are dropped (flag kept)
LOW_CARD_MAX = 10                 # <= this many levels -> one-hot, otherwise target encoding

# Cross-validation (5-fold stratified). CV is run on a stratified subsample of the
# TRAIN split so that the whole project runs on a laptop; the final models are fitted
# on the full train split and scored on the untouched test split.
# Set CV_MAX_ROWS = None to cross-validate on the full train split.
CV_FOLDS = 5
CV_MAX_ROWS = 60_000
