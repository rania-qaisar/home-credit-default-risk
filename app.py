"""Home Credit Default Risk - Streamlit dashboard.
Run locally:  streamlit run app.py"""
import base64
import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
TAB, FIG, ASSETS = ROOT / "reports" / "tables", ROOT / "reports" / "figures", ROOT / "app_assets"
NB_NAME = "Home_Credit_Default_Risk_Project.ipynb"
NB_PATH = next((p for p in (ROOT / "notebooks" / NB_NAME, ROOT / NB_NAME) if p.exists()), ROOT / "notebooks" / NB_NAME)

st.set_page_config(page_title="Home Credit Default Risk", page_icon="💳", layout="wide")
SHORT = {"lr_vanilla": "Logistic - vanilla", "lr_l2": "Logistic - L2 (Ridge)", "lr_l1": "Logistic - L1 (Lasso)",
         "tree": "Decision Tree", "rf": "Random Forest", "hgb": "Gradient Boosting (HistGB)"}
CAT_COLS = ["NAME_CONTRACT_TYPE", "CODE_GENDER", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
            "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE", "FLAG_OWN_CAR", "FLAG_OWN_REALTY"]
NUM_COLS = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "AGE_YEARS", "YEARS_EMPLOYED", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"]


# ------------------------------------------------------------------ data helpers
@st.cache_data(show_spinner="Loading data ...")
def load_csv(source, key, sample_frac=1.0):
    """Read a (possibly gzip-compressed) CSV from a path or an uploaded file. Uploaded files have no name, so gzip is detected from its first two bytes."""
    comp = "infer"
    if hasattr(source, "getvalue"):
        comp = "gzip" if source.getvalue()[:2] == b"\x1f\x8b" else None
    parts = []
    for chunk in pd.read_csv(source, compression=comp, chunksize=50000):
        if sample_frac < 1:
            chunk = chunk.sample(frac=sample_frac, random_state=0)
        for c in chunk.select_dtypes("float64").columns:
            chunk[c] = chunk[c].astype("float32")
        parts.append(chunk)
    return pd.concat(parts, ignore_index=True)


@st.cache_data
def load_table(name):
    p = TAB / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_resource(show_spinner="Loading model ...")
def load_bundle():
    import joblib
    p = ASSETS / "app_bundle.joblib"
    if not p.exists():
        return None, "app_assets/app_bundle.joblib not found - run: python scripts/build_app_assets.py"
    try:
        return joblib.load(p), None
    except Exception as e:  # e.g. different scikit-learn version
        return None, f"Could not load the model bundle ({type(e).__name__}). Rebuild it with: python scripts/build_app_assets.py"


def get_dataset():
    """Cleaned data comes from an uploaded CSV, or from a local file if one sits next to the app. Returns (None, msg) if neither exists."""
    up = st.sidebar.file_uploader("Cleaned CSV for the Data explorer (optional)", type=["csv", "gz"],
                                  help="Upload application_train_clean.csv.gz (created by Phase 1 of the notebook).")
    if up is not None:
        return load_csv(up, up.name + str(up.size), 0.4), f"uploaded file ({up.name}) - random 40 % of the rows are used to keep the app fast"
    full = next((p for p in (ROOT / "data" / "processed" / "application_train_clean.csv.gz", ROOT / "application_train_clean.csv.gz") if p.exists()), None)
    if full is not None:
        return load_csv(str(full), "full"), "local cleaned dataset"
    return None, "no data loaded - upload the cleaned CSV in the sidebar to use the Data explorer"


# ------------------------------------------------------------------ sections
def overview():
    st.title("💳 Home Credit Default Risk")
    st.caption("Rania Qaisar · 23F-0500 — leak-free default-prediction pipeline (cleaning, EDA, features, models, evaluation)")
    R = load_table("model_metrics_full.csv")
    df, src = get_dataset()
    c = st.columns(4)
    if df is not None:
        c[0].metric("Applicants in data source", f"{len(df):,}")
        if "TARGET" in df:
            c[1].metric("Default rate (TARGET = 1)", f"{100 * df['TARGET'].mean():.2f} %")
    else:
        c[0].metric("Applications (training file)", "307,511")
        c[1].metric("Default rate (TARGET = 1)", "8.07 %")
    if R is not None:
        b = R.loc[R.test_auc.idxmax()]
        c[2].metric("Best model (test ROC-AUC)", f"{b.test_auc:.4f}", SHORT.get(b.key, b.key), delta_color="off")
        c[3].metric("Models compared", len(R))
    st.caption(f"Data source: {src}")
    st.markdown("""
**What this app does**
* **Data explorer** - filter the cleaned applications and see default rates, distributions, correlations and missing values.
* **Model results** - leaderboard of six models (CV and held-out test ROC-AUC, precision / recall / F1, calibration), curves, odds ratios, risk deciles.
* **Predict default risk** - enter an applicant's details and get a risk score from the trained model.
* **Notebook viewer** - open the project notebook (or upload any executed `.ipynb`) and read it section by section.

**Pipeline in one line:** clean (row-wise) → stratified 70/15/15 split → fit imputers/scalers/encoders on train only → tune on validation → report once on test.
""")
    if R is not None:
        t = R.sort_values("test_auc", ascending=False)[["key", "cv_auc_mean", "cv_auc_std", "test_auc"]].copy()
        t["Model"] = t.key.map(SHORT)
        t["CV ROC-AUC"] = t.cv_auc_mean.round(4).astype(str) + " ± " + t.cv_auc_std.round(4).astype(str)
        st.dataframe(t[["Model", "CV ROC-AUC", "test_auc"]].rename(columns={"test_auc": "Test ROC-AUC"}), hide_index=True, width="stretch")


def explorer():
    st.header("Data explorer")
    df, src = get_dataset()
    st.caption(f"Data source: {src}")
    if df is None:
        st.info("Upload the cleaned dataset (application_train_clean.csv.gz) in the sidebar to explore it here. The other sections work without it.")
        return
    with st.expander("Filters", expanded=True):
        f = st.columns(5)
        m = pd.Series(True, index=df.index)
        for col, widget, label in ((f[0], "NAME_CONTRACT_TYPE", "Contract type"), (f[1], "CODE_GENDER", "Gender"), (f[2], "NAME_INCOME_TYPE", "Income type")):
            if widget in df:
                sel = col.multiselect(label, sorted(df[widget].dropna().unique()))
                if sel:
                    m &= df[widget].isin(sel)
        if "AGE_YEARS" in df:
            lo, hi = int(df.AGE_YEARS.min()), int(df.AGE_YEARS.max()) + 1
            a = f[3].slider("Age (years)", lo, hi, (lo, hi))
            m &= df.AGE_YEARS.between(*a)
        if "split" in df:
            sp = f[4].multiselect("Split", ["train", "val", "test"], default=["train", "val", "test"])
            m &= df.split.isin(sp)
    d = df[m]
    if len(d) == 0:
        st.warning("No rows match the filters."); return
    k = st.columns(4)
    k[0].metric("Applicants", f"{len(d):,}")
    k[1].metric("Default rate", f"{100 * d.TARGET.mean():.2f} %")
    k[2].metric("Median income", f"{d.AMT_INCOME_TOTAL.median():,.0f}")
    k[3].metric("Median credit", f"{d.AMT_CREDIT.median():,.0f}")
    t1, t2, t3, t4 = st.tabs(["Default rate by category", "Distributions", "Correlation with TARGET", "Missing values"])
    with t1:
        cats = [c for c in CAT_COLS if c in d]
        c1, c2 = st.columns([2, 1])
        col = c1.selectbox("Category", cats, index=cats.index("NAME_INCOME_TYPE") if "NAME_INCOME_TYPE" in cats else 0)
        min_n = c2.slider("Minimum applicants per level", 20, 1000, 100)
        g = d.assign(level=d[col].fillna("Missing")).groupby("level").TARGET.agg(rate="mean", n="size").reset_index().query("n >= @min_n")
        g["rate_pct"] = 100 * g.rate
        base = alt.Chart(g).mark_bar(color="#c0392b").encode(y=alt.Y("level:N", sort="-x", title=col), x=alt.X("rate_pct:Q", title="Default rate (%)"),
                                                          tooltip=["level", alt.Tooltip("rate_pct:Q", format=".2f"), "n"])
        rule = alt.Chart(pd.DataFrame({"x": [100 * d.TARGET.mean()]})).mark_rule(color="black", strokeDash=[4, 4]).encode(x="x:Q")
        st.altair_chart(base + rule, width="stretch")
        st.caption("Dashed line = average default rate of the filtered data. Hover a bar to see the number of applicants (n).")
    with t2:
        cols = [c for c in NUM_COLS if c in d]
        col = st.selectbox("Numeric feature", cols, index=0)
        s = d[[col, "TARGET"]].dropna()
        lo, hi = s[col].quantile([.01, .99])
        s = s[s[col].between(lo, hi)].assign(Outcome=lambda x: np.where(x.TARGET == 1, "Default", "Repaid"))
        ch = alt.Chart(s.sample(min(len(s), 40000), random_state=0)).transform_density(col, groupby=["Outcome"], as_=[col, "density"], extent=[float(lo), float(hi)]) \
            .mark_area(opacity=.45).encode(x=alt.X(f"{col}:Q"), y="density:Q", color=alt.Color("Outcome:N", scale=alt.Scale(domain=["Repaid", "Default"], range=["#3b6ea5", "#c0392b"])))
        st.altair_chart(ch, width="stretch")
        st.caption("Values between the 1st and 99th percentile; defaulters (red) vs repaid (blue).")
    with t3:
        num = d.select_dtypes("number").drop(columns=["SK_ID_CURR"], errors="ignore")
        r = num.sample(min(len(num), 60000), random_state=0).corr()["TARGET"].drop("TARGET").dropna().sort_values()
        top = pd.concat([r.head(10), r.tail(10)]).rename("pearson_r").reset_index().rename(columns={"index": "feature"})
        st.altair_chart(alt.Chart(top).mark_bar().encode(y=alt.Y("feature:N", sort="x"), x="pearson_r:Q",
                        color=alt.condition(alt.datum.pearson_r > 0, alt.value("#c0392b"), alt.value("#3b6ea5")), tooltip=["feature", alt.Tooltip("pearson_r:Q", format=".3f")]), width="stretch")
    with t4:
        ms = (d.isna().mean() * 100).sort_values(ascending=False).head(25).rename("missing_pct").reset_index().rename(columns={"index": "column"})
        st.altair_chart(alt.Chart(ms).mark_bar(color="#3b6ea5").encode(y=alt.Y("column:N", sort="-x"), x=alt.X("missing_pct:Q", title="% missing"), tooltip=["column", alt.Tooltip("missing_pct:Q", format=".1f")]), width="stretch")
    with st.expander("Preview rows"):
        st.dataframe(d.head(200), width="stretch")


def results():
    st.header("Model results")
    R = load_table("model_metrics_full.csv")
    if R is None:
        st.error("reports/tables/model_metrics_full.csv not found - run the notebook (Phase 5) first."); return
    R = R.assign(Model=R.key.map(SHORT)).sort_values("test_auc", ascending=False)
    metric = st.radio("Compare models by", ["test_auc", "cv_auc_mean", "test_pr_auc", "brier", "log_loss"], horizontal=True,
                      format_func=lambda x: {"test_auc": "Test ROC-AUC", "cv_auc_mean": "CV ROC-AUC", "test_pr_auc": "Test PR-AUC", "brier": "Brier (lower = better)", "log_loss": "Log-loss (lower = better)"}[x])
    bar = alt.Chart(R).mark_bar(color="#3b6ea5").encode(y=alt.Y("Model:N", sort=None), x=alt.X(f"{metric}:Q", scale=alt.Scale(zero=metric in ("brier", "log_loss"))), tooltip=["Model", alt.Tooltip(f"{metric}:Q", format=".4f")])
    st.altair_chart(bar, width="stretch")
    show = pd.DataFrame({"Model": R.Model, "CV ROC-AUC": R.cv_auc_mean.round(4).astype(str) + " ± " + R.cv_auc_std.round(4).astype(str), "Test ROC-AUC": R.test_auc.round(4),
                         "P/R/F1 @0.50": [f"{a:.3f} / {b:.3f} / {c:.3f}" for a, b, c in zip(R["P@0.5"], R["R@0.5"], R["F1@0.5"])], "Tuned thr.": R.thr_tuned.round(3),
                         "P/R/F1 @tuned": [f"{a:.3f} / {b:.3f} / {c:.3f}" for a, b, c in zip(R["P@tuned"], R["R@tuned"], R["F1@tuned"])],
                         "Log-loss": R.log_loss.round(4), "Brier": R.brier.round(4), "PR-AUC": R.test_pr_auc.round(4)})
    st.dataframe(show, hide_index=True, width="stretch")
    st.caption("Held-out test split. CV = 5-fold stratified, full pipeline re-fitted in every fold (60,000-row subsample of train). Thresholds were tuned on the validation split. "
               "Class-weighted models rank well but their probabilities are not calibrated (higher log-loss / Brier).")
    sel = st.selectbox("Model detail", list(R.key), format_func=SHORT.get)
    r = R[R.key == sel].iloc[0]
    c = st.columns(6)
    c[0].metric("Test ROC-AUC", f"{r.test_auc:.4f}"); c[1].metric("Precision @tuned", f"{r['P@tuned']:.3f}"); c[2].metric("Recall @tuned", f"{r['R@tuned']:.3f}")
    c[3].metric("F1 @tuned", f"{r['F1@tuned']:.3f}"); c[4].metric("Log-loss", f"{r.log_loss:.3f}"); c[5].metric("Brier", f"{r.brier:.3f}")
    st.subheader("Charts from the notebook")
    figs = sorted(FIG.glob("*.png")) if FIG.exists() else []
    if figs:
        pick = st.selectbox("Figure", figs, format_func=lambda p: p.stem[3:].replace("_", " ").capitalize() + f"  (Phase {int(p.stem[:2])})")
        st.image(str(pick), width="stretch")
    c1, c2 = st.columns(2)
    dec = load_table("risk_deciles.csv")
    if dec is not None:
        c1.subheader("Risk deciles (test)")
        c1.altair_chart(alt.Chart(dec.assign(rate=100 * dec.default_rate)).mark_bar(color="#c0392b").encode(x=alt.X("risk_decile:O", title="Predicted-risk decile (10 = riskiest)"), y=alt.Y("rate:Q", title="Actual default rate (%)"),
                        tooltip=["risk_decile", alt.Tooltip("rate:Q", format=".1f"), alt.Tooltip("lift:Q", format=".2f")]), width="stretch")
    orr = load_table("odds_ratios_all.csv")
    if orr is not None:
        o = orr.rename(columns={orr.columns[0]: "feature"}).sort_values("odds_ratio_shown")
        o = o[~o.feature.isin(["ORGANIZATION_TYPE", "OCCUPATION_TYPE"])]
        c2.subheader("Odds ratios (Lasso, +1 scaled unit)")
        c2.dataframe(pd.concat([o.head(8), o.tail(8)])[["feature", "odds_ratio_shown"]].rename(columns={"odds_ratio_shown": "odds ratio"}).round(3), hide_index=True, width="stretch")


def predict():
    st.header("Predict default risk")
    B, err = load_bundle()
    if B is None:
        st.error(err); return
    from src.features import add_features
    ch, rg, dflt = B["choices"], B["ranges"], B["defaults"]
    st.write("Enter the applicant's details. Anything not listed uses the typical (median / most common) value from the training data.")
    model_key = st.radio("Model", ["hgb", "lr_l1"], horizontal=True, format_func=lambda k: SHORT[k])
    c1, c2, c3 = st.columns(3)
    inc = c1.number_input("Annual income", 10000.0, 5e6, float(dflt["AMT_INCOME_TOTAL"]), 5000.0)
    credit = c1.number_input("Loan amount (credit)", 10000.0, 5e6, float(dflt["AMT_CREDIT"]), 10000.0)
    ann = c1.number_input("Loan annuity (per year)", 1000.0, 300000.0, float(dflt["AMT_ANNUITY"]), 1000.0)
    goods = c1.number_input("Goods price", 10000.0, 5e6, float(dflt["AMT_GOODS_PRICE"]), 10000.0)
    age = c2.slider("Age (years)", 20, 70, 40)
    emp_none = c2.checkbox("Not currently employed (pensioner / unemployed)")
    yrs = c2.slider("Years in current job", 0.0, 45.0, 0.0 if emp_none else 4.0, 0.5, disabled=emp_none)
    kids = c2.number_input("Number of children", 0, 10, int(dflt["CNT_CHILDREN"]))
    fam = c2.number_input("Family members", 1, 12, max(int(dflt["CNT_FAM_MEMBERS"]), 1))
    ext = {}
    for i in (1, 2, 3):
        col = f"EXT_SOURCE_{i}"
        known = c3.checkbox(f"{col} available", value=(i != 1))
        ext[col] = c3.slider(col, 0.0, 1.0, float(np.clip(rg[col][1], 0, 1)), 0.01, disabled=not known) if known else np.nan
    cat_in = {}
    cc = st.columns(5)
    for i, col in enumerate(CAT_COLS):
        opts = ch[col]
        cat_in[col] = cc[i % 5].selectbox(col, opts, index=opts.index(dflt[col]) if dflt[col] in opts else 0)
    if st.button("Predict default risk", type="primary"):
        row = dict(dflt)
        row.update(AMT_INCOME_TOTAL=inc, AMT_CREDIT=credit, AMT_ANNUITY=ann, AMT_GOODS_PRICE=goods, CNT_CHILDREN=kids, CNT_FAM_MEMBERS=fam, **ext)
        row.update({k: v for k, v in cat_in.items()})
        yrs_eff = np.nan if emp_none else yrs
        row.update(AGE_YEARS=age, DAYS_BIRTH=age * 365.25, YEARS_EMPLOYED=yrs_eff, DAYS_EMPLOYED=yrs_eff * 365.25, DAYS_EMPLOYED_ANOM=int(emp_none))
        X = pd.DataFrame([row])[B["cols"]]
        for c in B["cat_cols"]:
            X[c] = X[c].astype(object)
        Z = B["pre"].transform(add_features(X))
        model = B["models"][model_key]
        p = float(model.predict_proba(Z)[0, 1]); thr = B["thr"][model_key]
        band = int(np.searchsorted(B["bands"][model_key]["edges"], p)); rate = B["bands"][model_key]["rates"][band]
        a, b, c = st.columns(3)
        a.metric("Risk score", f"{p:.3f}", "above decision threshold" if p >= thr else "below decision threshold", delta_color="inverse" if p >= thr else "normal")
        b.metric("Risk group (1 = safest, 10 = riskiest)", f"{band + 1} of 10")
        c.metric("Similar applicants who defaulted", f"{100 * rate:.1f} %", help="Share of validation-set applicants in the same risk group who actually defaulted.")
        if p >= thr:
            st.error(f"HIGH RISK: score {p:.3f} is above the tuned decision threshold ({thr:.3f}).")
        else:
            st.success(f"LOWER RISK: score {p:.3f} is below the tuned decision threshold ({thr:.3f}).")
        st.caption("The score comes from a class-weighted model, so it ranks applicants well but is not a calibrated probability. Use the risk group and the last column for the real-world default rate.")
        if model_key == "lr_l1":
            contrib = pd.Series(model.coef_[0] * Z[0], index=B["names"]); contrib = contrib[contrib != 0]
            top = pd.concat([contrib.sort_values().head(6), contrib.sort_values().tail(6)]).rename("effect").reset_index().rename(columns={"index": "feature"})
            st.subheader("What drives this score (log-odds contribution)")
            st.altair_chart(alt.Chart(top).mark_bar().encode(y=alt.Y("feature:N", sort="x"), x="effect:Q", color=alt.condition(alt.datum.effect > 0, alt.value("#c0392b"), alt.value("#3b6ea5"))), width="stretch")
        st.info("Educational project - not a real credit decision.")


def render_notebook(nb, show_code):
    cells = nb.get("cells", [])
    heads = [(i, "".join(c["source"]).split("\n")[0].lstrip("# ").strip()) for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# ")]
    figs = sum(1 for c in cells if c["cell_type"] == "code" for o in c.get("outputs", []) if "image/png" in o.get("data", {}))
    k = st.columns(4); k[0].metric("Cells", len(cells)); k[1].metric("Code cells", sum(c["cell_type"] == "code" for c in cells)); k[2].metric("Figures", figs)
    k[3].metric("Errors", sum(1 for c in cells if c["cell_type"] == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"))
    opts = ["Whole notebook"] + [h for _, h in heads]
    pick = st.selectbox("Go to section", opts)
    lo, hi = 0, len(cells)
    if pick != "Whole notebook":
        j = [h for _, h in heads].index(pick); lo = heads[j][0]; hi = heads[j + 1][0] if j + 1 < len(heads) else len(cells)
    for c in cells[lo:hi]:
        src = "".join(c["source"])
        if c["cell_type"] == "markdown":
            st.markdown(src)
        elif c["cell_type"] == "code":
            if show_code and src.strip():
                st.code(src, language="python")
            for o in c.get("outputs", []):
                t = o.get("output_type")
                if t == "stream":
                    st.text("".join(o["text"])[:4000])
                elif t == "error":
                    st.code("\n".join(o.get("traceback", []))[:3000] if False else f"{o.get('ename')}: {o.get('evalue')}")
                elif "data" in o:
                    d = o["data"]
                    if "image/png" in d:
                        st.image(base64.b64decode("".join(d["image/png"])), width="stretch")
                    elif "text/html" in d:
                        components.html("".join(d["text/html"]), height=320, scrolling=True)
                    elif "text/plain" in d and not "".join(d["text/plain"]).startswith("<Figure"):
                        st.text("".join(d["text/plain"])[:3000])


def notebook_viewer():
    st.header("Notebook viewer")
    src = st.radio("Notebook", ["Project notebook (in this repository)", "Upload an executed .ipynb"], horizontal=True)
    show_code = st.toggle("Show code cells", value=False)
    nb = None
    if src.startswith("Project"):
        if NB_PATH.exists():
            nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
        else:
            st.warning("notebooks/Home_Credit_Default_Risk_Project.ipynb not found.")
    else:
        up = st.file_uploader("Upload a Jupyter notebook", type=["ipynb"])
        if up is not None:
            try:
                nb = json.loads(up.getvalue().decode("utf-8"))
                if "cells" not in nb:
                    raise ValueError
            except Exception:
                st.error("This file is not a valid .ipynb notebook."); nb = None
    if nb:
        render_notebook(nb, show_code)


SECTIONS = {"Overview": overview, "Data explorer": explorer, "Model results": results, "Predict default risk": predict, "Notebook viewer": notebook_viewer}
choice = st.sidebar.radio("Section", list(SECTIONS))
SECTIONS[choice]()
