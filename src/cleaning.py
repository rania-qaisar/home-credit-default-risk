"""Phase 1 - stateless cleaning (row-wise rules that cannot leak) + missing-value audit."""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.base import BaseEstimator, TransformerMixin
from .config import *

NEG_DAY_COLS = ["DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_ID_PUBLISH",
                "DAYS_REGISTRATION", "DAYS_LAST_PHONE_CHANGE"]
EMPLOYED_SENTINEL = 365243


def clean_raw(df):
    """Deterministic fixes that only look at a single row -> safe before the split."""
    d = df.copy()
    # 1. sentinel 365243 in DAYS_EMPLOYED: flag, then replace with NaN
    d["DAYS_EMPLOYED_ANOM"] = (d["DAYS_EMPLOYED"] == EMPLOYED_SENTINEL).astype("int8")
    d["DAYS_EMPLOYED"] = d["DAYS_EMPLOYED"].replace(EMPLOYED_SENTINEL, np.nan)
    # 2. negative day counts -> positive "days since" scale (+ year versions)
    for c in NEG_DAY_COLS:
        d[c] = -d[c]
    d["AGE_YEARS"] = d["DAYS_BIRTH"] / 365.25
    d["YEARS_EMPLOYED"] = d["DAYS_EMPLOYED"] / 365.25
    # 3. rare / invalid categorical codes -> NaN (later filled with an explicit 'Missing' level)
    obj_cols = d.select_dtypes(exclude="number").columns
    for c in obj_cols:
        d[c] = d[c].replace({"XNA": np.nan, "Unknown": np.nan})
    return d


# ----------------------------------------------------------------------------------
# Missing-value taxonomy (audit on the TRAIN split only)
# ----------------------------------------------------------------------------------
def _cramers_v(a, b):
    ct = pd.crosstab(a, b)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return 0.0, 1.0
    chi2, p, _, _ = chi2_contingency(ct, correction=False)
    n = ct.values.sum()
    return float(np.sqrt(chi2 / (n * (min(ct.shape) - 1)))), float(p)


def missing_taxonomy(df, v_threshold=0.10):
    """Classify every column that has NaNs as STRUCTURAL / MAR / MCAR-like.

    structural : the NaN is fully explained by another column (e.g. OWN_CAR_AGE is
                 empty exactly when FLAG_OWN_CAR == 'N')
    MAR        : the missingness indicator is associated (Cramer's V >= threshold)
                 with TARGET or another observed variable
    MCAR-like  : no detectable association (MCAR can never be *proven*, only not rejected)
    """
    drivers = [TARGET, "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_CONTRACT_TYPE",
               "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "DAYS_EMPLOYED_ANOM",
               "REGION_RATING_CLIENT"]
    drivers = [c for c in drivers if c in df.columns]
    rows = []
    miss = df.isna().mean()
    for col in miss[miss > 0].index:
        flag = df[col].isna()
        best_v, best_drv, struct_drv = 0.0, "", ""
        for drv in drivers:
            if drv == col:
                continue
            v, _ = _cramers_v(flag, df[drv].fillna("NA"))
            if v > best_v:
                best_v, best_drv = v, drv
            # structural test: a level of drv that (almost) always has the NaN and
            # accounts for (almost) all NaNs
            if drv != TARGET:
                g = flag.groupby(df[drv].fillna("NA"))
                share_missing_in_level = g.mean()
                share_of_all_missing = g.sum() / flag.sum()
                ok = (share_missing_in_level > 0.98) & (share_of_all_missing > 0.95)
                if ok.any():
                    struct_drv = f"{drv}={ok.idxmax()}"
        v_t, p_t = _cramers_v(flag, df[TARGET]) if TARGET in df else (np.nan, np.nan)
        if struct_drv:
            kind = "Structural null"
        elif best_v >= v_threshold:
            kind = "MAR"
        else:
            kind = "MCAR-like"
        rows.append({"column": col, "missing_pct": round(100 * miss[col], 2), "type": kind,
                     "strongest_driver": best_drv, "cramers_v": round(best_v, 3),
                     "structural_rule": struct_drv, "v_vs_target": round(v_t, 3),
                     "p_vs_target": p_t})
    return pd.DataFrame(rows).sort_values("missing_pct", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------------
# Fit-on-train transformers (these LEARN something, so they live inside the pipeline)
# ----------------------------------------------------------------------------------
class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip columns to train-set percentiles (default 1 % / 99 %)."""

    def __init__(self, columns=(), lower=0.01, upper=0.99):
        self.columns = columns
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        self.bounds_ = {c: (X[c].quantile(self.lower), X[c].quantile(self.upper))
                        for c in self.columns if c in X.columns}
        return self

    def transform(self, X):
        X = X.copy()
        for c, (lo, hi) in self.bounds_.items():
            X[c] = X[c].clip(lo, hi)
        return X


class MissingValueHandler(BaseEstimator, TransformerMixin):
    """Learn on TRAIN which columns are > threshold missing. Those columns are dropped but
    a binary `<col>_ISNA` flag is kept (the 'missingness itself is informative' policy).
    Remaining categorical NaNs become an explicit 'Missing' level."""

    def __init__(self, threshold=MISSING_DROP_THRESHOLD):
        self.threshold = threshold

    def fit(self, X, y=None):
        m = X.isna().mean()
        self.drop_cols_ = list(m[m > self.threshold].index)
        return self

    def transform(self, X):
        X = X.copy()
        flags = {f"{c}_ISNA": X[c].isna().astype("int8") for c in self.drop_cols_ if c in X}
        X = X.drop(columns=[c for c in self.drop_cols_ if c in X])
        for c in X.select_dtypes(exclude="number").columns:
            X[c] = X[c].astype(object).where(X[c].notna(), "Missing")
        if flags:
            X = pd.concat([X, pd.DataFrame(flags, index=X.index)], axis=1)
        return X
