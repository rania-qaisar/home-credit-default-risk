"""Data acquisition, shape verification and the strict stratified split."""
import pandas as pd
from sklearn.model_selection import train_test_split
from .config import *


def load_raw():
    train = pd.read_csv(DATA_DIR / "application_train.csv")
    test = pd.read_csv(DATA_DIR / "application_test.csv")
    return train, test


def verify_shapes(train, test):
    """Compare the shapes we actually received against the assignment table."""
    rows = []
    for name, df in (("application_train.csv", train), ("application_test.csv", test)):
        exp = EXPECTED_SHAPES[name]
        rows.append({"file": name, "expected_rows": exp[0], "expected_cols": exp[1],
                     "actual_rows": df.shape[0], "actual_cols": df.shape[1],
                     "match": tuple(df.shape) == exp})
    return pd.DataFrame(rows)


def stratified_split(df):
    """70/15/15 stratified split on TARGET. Done BEFORE fitting any imputer, scaler,
    encoder or resampler (the anti-leakage rule)."""
    trainval, test = train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET],
                                      random_state=RANDOM_STATE)
    rel_val = VAL_SIZE / (1 - TEST_SIZE)
    train, val = train_test_split(trainval, test_size=rel_val, stratify=trainval[TARGET],
                                  random_state=RANDOM_STATE)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def split_xy(df):
    X = df.drop(columns=[TARGET, ID_COL], errors="ignore")
    y = df[TARGET].astype(int).values if TARGET in df else None
    return X, y


def load_splits():
    return tuple(pd.read_parquet(ART_DIR / f"{n}.parquet") for n in ("train", "val", "test"))
