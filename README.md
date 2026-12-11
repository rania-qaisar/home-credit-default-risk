# Home Credit Default Risk

A leak-free, end-to-end machine-learning project that predicts whether a loan applicant will have payment difficulties (`TARGET = 1`) or repay on time (`TARGET = 0`), using the Home Credit application data. It includes the full analysis notebook, reusable Python modules, and an interactive Streamlit dashboard.

**Live app:** <app-link>

---

## Highlights

- **Data:** 307,511 loan applications × 122 features; only 8.07 % are defaulters (11.4 : 1 imbalance).
- **Cleaning:** fixed the `DAYS_EMPLOYED = 365243` sentinel (18 % of rows), negative day counts, `XNA` placeholders and heavy outliers, and built a missing-value taxonomy (4 structural, 53 MAR, 15 MCAR-like).
- **No data leakage:** the stratified 70/15/15 split happens first; every imputer, scaler, encoder and winsoriser is fitted on the training split only, and cross-validation refits the whole pipeline inside each fold.
- **Features:** 12 engineered financial features (e.g. credit-to-income, annuity-to-income, loan-to-value, external-score aggregates).
- **Models:** OLS diagnostic, logistic regression (vanilla / L2 / L1), decision tree, random forest and gradient boosting.
- **Best model:** gradient boosting, test ROC-AUC **0.7684**. The L1 (Lasso) logistic regression is the best interpretable model (0.7543) and zeroes out 117 of 229 predictors.
- **Strongest risk drivers:** the external credit scores `EXT_SOURCE_1/2/3`, the annuity-to-income ratio and the regional rating.

## Results (held-out test split)

| Model | CV ROC-AUC (5-fold) | Test ROC-AUC |
|---|---|---|
| HistGradientBoosting | 0.7505 ± 0.0110 | **0.7684** |
| Logistic Regression L1 (Lasso) | 0.7477 ± 0.0107 | 0.7543 |
| Random Forest | 0.7419 ± 0.0109 | 0.7536 |
| Logistic Regression (vanilla) | 0.7459 ± 0.0116 | 0.7531 |
| Logistic Regression L2 (Ridge) | 0.7467 ± 0.0111 | 0.7526 |
| Decision Tree | 0.7129 ± 0.0137 | 0.7311 |

Accuracy is not used as a metric: "approve everybody" already scores 91.9 % while catching no defaulters. Models are compared with ROC-AUC, PR-AUC, class-1 precision / recall / F1 (default and tuned threshold), log-loss and Brier score.

## Streamlit app

The app (`app.py`) has five sections:

1. **Overview**: key numbers and the model leaderboard.
2. **Data explorer**: filter the cleaned data and view default rates by category, distributions, correlations with `TARGET` and missing values. It needs the cleaned dataset: upload `application_train_clean.csv.gz` in the sidebar, or place that file next to `app.py` when running locally.
3. **Model results**: model comparison, charts from the notebook, risk deciles and odds ratios.
4. **Predict default risk**: enter an applicant's details and get a risk score, a risk group (1–10) and the observed default rate of similar applicants.
5. **Notebook viewer**: read the project notebook, or upload any executed `.ipynb`, section by section.

Run it locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Use Python 3.12 (the bundled model was built with scikit-learn 1.9.1). If the model fails to load because of a version difference, rebuild it with `python scripts/build_app_assets.py` (the notebook must have been run first).

## Run the notebook

1. Create a folder named `data/` in the project root and put the three dataset files in it:
   `application_train.csv`, `application_test.csv`, `HomeCredit_columns_description.csv`
   (the raw and cleaned datasets are not stored in this repository).
2. Install the packages (Python 3.12 or newer): `pip install -r requirements-notebook.txt`
3. Open `Home_Credit_Default_Risk_Project.ipynb` and choose **Kernel → Restart & Run All**. A full run takes roughly 15–25 minutes; models and cross-validation scores are cached in `artifacts/`, so a second run is much faster.

The notebook covers five phases: (1) data cleaning, (2) exploratory data analysis and statistical tests, (3) feature engineering and imbalance handling, (4) modelling, (5) evaluation, thresholds and explainability. Phase 1 also exports the cleaned datasets to `data/processed/`.

## Project structure

```
app.py                                   Streamlit dashboard
Home_Credit_Default_Risk_Project.ipynb   Full analysis (Phases 1-5, with outputs)
src/                                     Reusable code: config, data, cleaning, features,
                                         preprocessing pipeline, models, evaluation, plotting
app_assets/                              Trained model bundle used by the app
reports/                                 Result tables and figures produced by the notebook
scripts/build_app_assets.py              Rebuilds the app model bundle from the notebook output
requirements.txt                         Packages for the Streamlit app
requirements-notebook.txt                Packages for running the notebook
```

## Method in brief

1. **Clean** row-wise issues, then **split** (stratified 70 / 15 / 15) before fitting anything.
2. **Pipeline** (fitted on train only): winsorise → drop columns above 60 % missing (keeping `_ISNA` flags) → median imputation with indicators + `RobustScaler` for numeric columns, one-hot encoding for low-cardinality categoricals, cross-fitted target encoding for `ORGANIZATION_TYPE` and `OCCUPATION_TYPE`.
3. **Imbalance:** compared no handling, `class_weight='balanced'`, under-sampling and SMOTE; `class_weight` was kept.
4. **Tune** regularisation strength and decision thresholds on the validation split; report once on the test split.


**Rania Qaisar**
