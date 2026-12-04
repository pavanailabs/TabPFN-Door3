"""Domain features for employee attrition."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model

EDU = {"High School": 0, "Bachelors": 1, "Masters": 2, "PhD": 3}


class DomainFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        inc = pd.to_numeric(X["monthly_income"], errors="coerce")
        self.lvl_med_ = inc.groupby(X["job_level"]).median().to_dict()
        self.role_med_ = inc.groupby(X["job_role"].astype(str)).median().to_dict()
        self.glob_med_ = float(inc.median())
        return self

    def transform(self, X):
        X = X.copy()
        num = lambda c: pd.to_numeric(X[c], errors="coerce").astype(float)
        inc = num("monthly_income")
        lvl = X["job_level"].map(self.lvl_med_).astype(float).fillna(self.glob_med_)
        role = X["job_role"].astype(str).map(self.role_med_).astype(float).fillna(self.glob_med_)
        X["income_vs_level"] = inc / lvl
        X["income_vs_role"] = inc / role
        yac, twy = num("years_at_company"), num("total_working_years")
        X["tenure_share"] = yac / (twy + 1.0)
        X["promo_stall"] = num("years_since_promotion") / (yac + 1.0)
        X["hop_rate"] = num("num_prior_companies") / (twy + 1.0)
        X["career_start_age"] = num("age") - twy
        X["edu_ord"] = X["education_level"].map(EDU).astype(float)
        return X


class UnivariateFilter(BaseEstimator, TransformerMixin):
    """Drop columns whose univariate AUC (target rate per value/bin, learned in
    fit on the training fold) is within `tol` of 0.5. Logs dropped columns."""

    def __init__(self, tol=0.01, bins=20):
        self.tol = tol
        self.bins = bins

    def fit(self, X, y):
        from sklearn.metrics import roc_auc_score
        y = pd.Series(np.asarray(y))
        pos = sorted(y.dropna().unique().tolist(), key=str)[-1]
        yb = (y == pos).astype(float).values
        self.drop_ = []
        for c in X.columns:
            s = X[c]
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.nunique() > self.bins:
                key = pd.qcut(s.astype(float), self.bins, labels=False, duplicates="drop")
            else:
                key = s.astype(str)
            key = pd.Series(np.asarray(key)).astype(str)
            rate = pd.Series(yb).groupby(key).mean()
            auc = roc_auc_score(yb, key.map(rate).values)
            if abs(auc - 0.5) < self.tol:
                self.drop_.append(c)
        print("UnivariateFilter dropped:", self.drop_)
        return self

    def transform(self, X):
        return X.drop(columns=self.drop_, errors="ignore")


pipeline = Pipeline([
    ("sel", UnivariateFilter()),
    ("model", get_model("tabpfn")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="filter_no_domain",
    description="Attribution: univariate filter (tol 0.01) on raw columns only, domain features removed: drop columns with univariate AUC within 0.01 of 0.5 (target rate per value / 20 quantile bins, learned in fit). Domain: income vs job_level/job_role median (fit-learned), tenure share, promotion stall, job-hop rate, career start age, ordinal education",
    based_on="009_univariate_filter",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
