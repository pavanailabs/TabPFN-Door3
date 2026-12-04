"""Pay relative to the role x level band, learned in fit()."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model


class PayBand(BaseEstimator, TransformerMixin):
    """Replace monthly_income with income / median income of the same job_role x job_level (fallback: job_level, global)."""

    def fit(self, X, y=None):
        inc = pd.to_numeric(X["monthly_income"], errors="coerce")
        key = X["job_role"].astype(str) + "|" + X["job_level"].astype(str)
        self.band_ = inc.groupby(key).median().to_dict()
        self.level_ = inc.groupby(X["job_level"].astype(str)).median().to_dict()
        self.global_ = float(inc.median())
        return self

    def transform(self, X):
        X = X.copy()
        inc = pd.to_numeric(X["monthly_income"], errors="coerce").astype(float)
        key = X["job_role"].astype(str) + "|" + X["job_level"].astype(str)
        lvl = X["job_level"].astype(str)
        med = np.array([self.band_.get(k, self.level_.get(l, self.global_)) for k, l in zip(key, lvl)], dtype=float)
        X["pay_vs_band"] = inc.values / med
        return X.drop(columns=["monthly_income"])


class DropCols(BaseEstimator, TransformerMixin):
    """Drop columns known to be redundant from the schema."""

    def __init__(self, cols=("department",)):
        self.cols = cols

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=list(self.cols), errors="ignore")


class EducationOrdinal(BaseEstimator, TransformerMixin):
    """Replace education_level with its ordered code; unknown/missing -> NaN (stateless)."""

    ORDER = {"High School": 0.0, "Bachelors": 1.0, "Masters": 2.0, "PhD": 3.0}

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["education_level"] = X["education_level"].map(lambda v: self.ORDER.get(v, np.nan) if not pd.isna(v) else np.nan).astype(float)
        return X


class PriorExperience(BaseEstimator, TransformerMixin):
    """Replace total_working_years with years worked before joining (stateless)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        tot = pd.to_numeric(X["total_working_years"], errors="coerce").astype(float)
        yac = pd.to_numeric(X["years_at_company"], errors="coerce").astype(float)
        age = pd.to_numeric(X["age"], errors="coerce").astype(float)
        X["prior_experience_years"] = (tot - yac).clip(lower=0.0)
        X["career_start_age"] = age - tot
        return X.drop(columns=["total_working_years", "age"])


pipeline = Pipeline([
    ("payband", PayBand()),
    ("drop", DropCols()),
    ("edu", EducationOrdinal()),
    ("prior", PriorExperience()),
    ("model", get_model(
        "tabpfn",
        inference_config={
            "PREPROCESS_TRANSFORMS": [
                {"name": name, "categorical_name": "onehot",
                 "append_original": False, "differentiable": False,
                 "global_transformer_name": None, "max_features_per_estimator": 2048,
                 "max_onehot_cardinality": 10, "random_sign_flip_numericals": False}
                for name, cat in [
                    ("none", "ordinal"),
                    ("safepower", "ordinal_shuffled"),
                    ("squashing_scaler_default", "ordinal_shuffled"),
                    ("quantile_norm", "ordinal"),
                ]
            ],
        },
    )),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="onehot_low_card",
    description="payband_replaces_income + categorical encoding onehot with max_onehot_cardinality=10 on all 4 pipelines (gender, marital_status, work_mode, AI-tools flag one-hot; job_role falls back to ordinal) instead of ordinal/ordinal_shuffled.",
    based_on="004_payband_replaces_income",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
