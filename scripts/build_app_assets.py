"""Build the small files the Streamlit app needs (run after the notebook, from the project root):
    python scripts/build_app_assets.py
Creates app_assets/app_bundle.joblib (fitted preprocessing pipeline + 2 models + form defaults)
and app_assets/sample_clean.csv.gz (20,000-row stratified sample of the cleaned data)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import *
from src.evaluation import best_f1_threshold
from src.modeling import build_matrices, predict_proba, train_or_load

OUT = ROOT / "app_assets"; OUT.mkdir(exist_ok=True)
M = build_matrices()
tr, va, te = (pd.read_parquet(ART_DIR / f"{n}.parquet") for n in ("train", "val", "test"))
cols = [c for c in tr.columns if c not in (TARGET, ID_COL)]
cat_cols = list(tr[cols].select_dtypes(exclude="number").columns)
num_cols = [c for c in cols if c not in cat_cols]
defaults = {c: (float(tr[c].median()) if c in num_cols else str(tr[c].mode().iloc[0])) for c in cols}
choices = {c: sorted(tr[c].dropna().unique().tolist()) + (["Missing"] if tr[c].isna().any() else []) for c in cat_cols}
ranges = {c: [float(tr[c].quantile(.01)), float(tr[c].median()), float(tr[c].quantile(.99))] for c in num_cols}
models, thr, bands = {}, {}, {}
for k in ("hgb", "lr_l1"):
    m = train_or_load(k, M["Ztr"], M["ytr"]); p = predict_proba(m, M["Zva"])
    models[k] = m; thr[k] = best_f1_threshold(M["yva"], p)
    edges = np.quantile(p, np.arange(.1, 1, .1)); dec = np.searchsorted(edges, p)
    bands[k] = {"edges": edges, "rates": [float(M["yva"][dec == d].mean()) for d in range(10)]}
joblib.dump({"pre": M["pre"], "models": models, "thr": thr, "bands": bands, "names": M["names"], "cols": cols, "cat_cols": cat_cols,
             "defaults": defaults, "choices": choices, "ranges": ranges}, OUT / "app_bundle.joblib", compress=3)
allc = pd.concat([d.assign(split=n) for n, d in zip(["train", "val", "test"], [tr, va, te])], ignore_index=True)
smp, _ = train_test_split(allc, train_size=20000, stratify=allc[TARGET], random_state=RANDOM_STATE)
smp.to_csv(OUT / "sample_clean.csv.gz", index=False)
print("done", {k: round(v, 3) for k, v in thr.items()}, [p.name for p in OUT.iterdir()])
