"""Model zoo, cached matrices and cached training so notebooks can be re-run quickly."""
import json
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from .config import *
from .data import split_xy
from .features import add_features
from .preprocess import build_preprocessor, feature_names

warnings.filterwarnings("ignore")
MODEL_DIR = ART_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True, parents=True)
PARAMS_FILE = TAB_DIR / "best_params.json"

DISPLAY = {
    "lr_vanilla": "Logistic Regression - vanilla (C=1e6, no class weights)",
    "lr_l2": "Logistic Regression - L2/Ridge (tuned C, class_weight=balanced)",
    "lr_l1": "Logistic Regression - L1/Lasso (tuned C, class_weight=balanced)",
    "tree": "Decision Tree (max_depth=6, class_weight=balanced)",
    "rf": "Random Forest (120 trees, depth 12, balanced_subsample)",
    "hgb": "HistGradientBoosting (early stopping, class_weight=balanced)",
}


def load_params():
    return json.loads(PARAMS_FILE.read_text()) if PARAMS_FILE.exists() else {}


def save_params(**kw):
    p = load_params(); p.update(kw); PARAMS_FILE.write_text(json.dumps(p, indent=2))


def make_model(key):
    p = load_params()
    if key == "lr_vanilla":
        return LogisticRegression(C=1e6, max_iter=500, random_state=RANDOM_STATE)
    if key == "lr_l2":
        return LogisticRegression(C=p.get("C_l2", 0.1), class_weight="balanced", max_iter=500,
                                  random_state=RANDOM_STATE)
    if key == "lr_l1":
        return LogisticRegression(C=p.get("C_l1", 0.01), l1_ratio=1, solver="liblinear",
                                  class_weight="balanced", max_iter=300, random_state=RANDOM_STATE)
    if key == "tree":
        return DecisionTreeClassifier(max_depth=6, min_samples_leaf=200, class_weight="balanced",
                                      random_state=RANDOM_STATE)
    if key == "rf":
        return RandomForestClassifier(n_estimators=120, max_depth=12, min_samples_leaf=100,
                                      max_features="sqrt", class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=RANDOM_STATE)
    if key == "hgb":
        return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                                              min_samples_leaf=100, l2_regularization=1.0,
                                              early_stopping=True, validation_fraction=0.1,
                                              n_iter_no_change=20, class_weight="balanced",
                                              random_state=RANDOM_STATE)
    raise KeyError(key)


MODEL_KEYS = list(DISPLAY)


# ------------------------------------------------------------------ matrices
def build_matrices(force=False):
    """Add domain features, fit the preprocessor on TRAIN only, transform val/test/kaggle-test."""
    f = ART_DIR / "matrices.joblib"
    if f.exists() and not force:
        return joblib.load(f)
    tr, va, te = (pd.read_parquet(ART_DIR / f"{n}.parquet") for n in ("train", "val", "test"))
    tr, va, te = (add_features(d) for d in (tr, va, te))
    Xtr, ytr = split_xy(tr); Xva, yva = split_xy(va); Xte, yte = split_xy(te)
    pre = build_preprocessor()
    Ztr = pre.fit_transform(Xtr, ytr)               # <- the ONLY fit
    out = dict(pre=pre, names=feature_names(pre),
               Ztr=Ztr.astype("float32"), ytr=ytr,
               Zva=pre.transform(Xva).astype("float32"), yva=yva,
               Zte=pre.transform(Xte).astype("float32"), yte=yte)
    joblib.dump(out, f)
    # train features (un-transformed) for the CV pipelines and EDA
    tr.to_parquet(ART_DIR / "train_fe.parquet"); va.to_parquet(ART_DIR / "val_fe.parquet")
    te.to_parquet(ART_DIR / "test_fe.parquet")
    return out


def train_or_load(key, Z, y, force=False):
    f = MODEL_DIR / f"{key}.joblib"
    if f.exists() and not force:
        return joblib.load(f)
    m = make_model(key).fit(Z, y)
    joblib.dump(m, f)
    return m


def predict_proba(m, Z):
    return m.predict_proba(Z)[:, 1]
