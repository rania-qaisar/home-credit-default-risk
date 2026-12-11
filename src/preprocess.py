"""Leak-free preprocessing pipeline (Phase 3): everything that learns from data is fitted on
TRAIN only - winsorising bounds, drop list, imputation medians, scaler, encoders."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import KFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, TargetEncoder
from .cleaning import MissingValueHandler, Winsorizer
from .config import *

WINSOR_COLS = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
               "OBS_30_CNT_SOCIAL_CIRCLE", "DEF_30_CNT_SOCIAL_CIRCLE",
               "OBS_60_CNT_SOCIAL_CIRCLE", "DEF_60_CNT_SOCIAL_CIRCLE",
               "AMT_REQ_CREDIT_BUREAU_QRT", "AMT_REQ_CREDIT_BUREAU_YEAR",
               "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "INCOME_PER_PERSON",
               "CREDIT_GOODS_RATIO", "CREDIT_TERM", "CHILDREN_RATIO", "EMPLOYED_AGE_RATIO"]


def _num_cols(X):
    return list(X.select_dtypes(include="number").columns)


def _low_card(X):
    cat = X.select_dtypes(exclude="number")
    return [c for c in cat.columns if cat[c].nunique() <= LOW_CARD_MAX]


def _high_card(X):
    cat = X.select_dtypes(exclude="number")
    return [c for c in cat.columns if cat[c].nunique() > LOW_CARD_MAX]


def build_preprocessor():
    num = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scale", RobustScaler())])
    low = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01,
                        sparse_output=False)
    # sklearn's TargetEncoder cross-fits (5 internal folds) inside fit_transform, so the
    # training rows never see their own label -> in-fold target encoding, leak-free.
    high = TargetEncoder(target_type="binary", cv=KFold(5, shuffle=True, random_state=RANDOM_STATE))
    ct = ColumnTransformer([("num", num, _num_cols), ("ohe", low, _low_card),
                            ("te", high, _high_card)], remainder="drop",
                           verbose_feature_names_out=False, sparse_threshold=0)
    return Pipeline([("winsor", Winsorizer(columns=WINSOR_COLS)),
                     ("missing", MissingValueHandler()),
                     ("ct", ct)])


def feature_names(pre):
    return list(pre.named_steps["ct"].get_feature_names_out())
