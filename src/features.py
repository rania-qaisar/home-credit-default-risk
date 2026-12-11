"""Phase 3 - domain features (all row-wise ratios -> no leakage, safe before the split)."""
import numpy as np
import pandas as pd

FEATURE_DOC = {
    "CREDIT_INCOME_RATIO": "AMT_CREDIT / AMT_INCOME_TOTAL - loan size relative to earning power",
    "ANNUITY_INCOME_RATIO": "AMT_ANNUITY / AMT_INCOME_TOTAL - debt-service burden (DTI proxy)",
    "CREDIT_TERM": "AMT_ANNUITY / AMT_CREDIT - monthly repayment rate (inverse of loan term)",
    "CREDIT_GOODS_RATIO": "AMT_CREDIT / AMT_GOODS_PRICE - loan-to-value (financing beyond the goods price)",
    "EMPLOYED_AGE_RATIO": "DAYS_EMPLOYED / DAYS_BIRTH - share of life spent in current job (stability)",
    "INCOME_PER_PERSON": "AMT_INCOME_TOTAL / CNT_FAM_MEMBERS - per-capita household income",
    "CHILDREN_RATIO": "CNT_CHILDREN / CNT_FAM_MEMBERS - dependency load",
    "EXT_SOURCE_MEAN": "mean of the 3 external credit scores - consolidated bureau-style score",
    "EXT_SOURCE_MIN": "min of the 3 external scores - worst-case signal",
    "EXT_SOURCE_2X3": "EXT_SOURCE_2 * EXT_SOURCE_3 - joint strength of the two best-populated external scores",
    "LOG_AMT_INCOME": "log1p(AMT_INCOME_TOTAL) - de-skewed for linear / distance models",
    "LOG_AMT_CREDIT": "log1p(AMT_CREDIT) - de-skewed for linear / distance models",
}


def _div(a, b):
    out = a / b.replace(0, np.nan)
    return out.replace([np.inf, -np.inf], np.nan)


def add_features(df):
    d = df.copy()
    d["CREDIT_INCOME_RATIO"] = _div(d["AMT_CREDIT"], d["AMT_INCOME_TOTAL"])
    d["ANNUITY_INCOME_RATIO"] = _div(d["AMT_ANNUITY"], d["AMT_INCOME_TOTAL"])
    d["CREDIT_TERM"] = _div(d["AMT_ANNUITY"], d["AMT_CREDIT"])
    d["CREDIT_GOODS_RATIO"] = _div(d["AMT_CREDIT"], d["AMT_GOODS_PRICE"])
    d["EMPLOYED_AGE_RATIO"] = _div(d["DAYS_EMPLOYED"], d["DAYS_BIRTH"])
    d["INCOME_PER_PERSON"] = _div(d["AMT_INCOME_TOTAL"], d["CNT_FAM_MEMBERS"])
    d["CHILDREN_RATIO"] = _div(d["CNT_CHILDREN"], d["CNT_FAM_MEMBERS"])
    ext = d[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    d["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    d["EXT_SOURCE_MIN"] = ext.min(axis=1)
    d["EXT_SOURCE_2X3"] = d["EXT_SOURCE_2"] * d["EXT_SOURCE_3"]
    d["LOG_AMT_INCOME"] = np.log1p(d["AMT_INCOME_TOTAL"])
    d["LOG_AMT_CREDIT"] = np.log1p(d["AMT_CREDIT"])
    # DAYS_BIRTH / DAYS_EMPLOYED are exact multiples of AGE_YEARS / YEARS_EMPLOYED -> drop the duplicates
    # (perfect collinearity would make coefficients / odds ratios meaningless)
    return d.drop(columns=["DAYS_BIRTH", "DAYS_EMPLOYED"])
