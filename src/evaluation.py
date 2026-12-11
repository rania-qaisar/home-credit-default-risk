"""Phase 5 helpers: metrics at default / tuned thresholds, CV, curves."""
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from .config import *
from .modeling import make_model
from .preprocess import build_preprocessor


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    i = int(np.nanargmax(f1))
    return float(thr[i])


def prf(y, p, t):
    pred = (p >= t).astype(int)
    return (precision_score(y, pred, zero_division=0), recall_score(y, pred),
            f1_score(y, pred))


def holdout_row(y_val, p_val, y_te, p_te):
    t_star = best_f1_threshold(y_val, p_val)          # tuned on VALIDATION, never on test
    p50, r50, f50 = prf(y_te, p_te, 0.5)
    pt, rt, ft = prf(y_te, p_te, t_star)
    return {"test_auc": roc_auc_score(y_te, p_te), "test_pr_auc": average_precision_score(y_te, p_te),
            "thr_tuned": t_star, "P@0.5": p50, "R@0.5": r50, "F1@0.5": f50,
            "P@tuned": pt, "R@tuned": rt, "F1@tuned": ft,
            "log_loss": log_loss(y_te, np.clip(p_te, 1e-7, 1 - 1e-7)),
            "brier": brier_score_loss(y_te, p_te)}


def cv_auc(key, train_fe, n_rows=CV_MAX_ROWS, folds=CV_FOLDS):
    """5-fold stratified CV of the FULL pipeline (preprocessor + model) -> every fold fits its
    own winsoriser / imputer / scaler / target-encoder (leak-free)."""
    df = train_fe
    if n_rows and len(df) > n_rows:
        df, _ = train_test_split(df, train_size=n_rows, stratify=df[TARGET], random_state=RANDOM_STATE)
    X = df.drop(columns=[TARGET, ID_COL]); y = df[TARGET].astype(int).values
    pipe = Pipeline([("prep", build_preprocessor()), ("clf", make_model(key))])
    cv = StratifiedKFold(folds, shuffle=True, random_state=RANDOM_STATE)
    s = cross_validate(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=1)["test_score"]
    return {"cv_auc_mean": float(s.mean()), "cv_auc_std": float(s.std()), "cv_rows": int(len(df))}
