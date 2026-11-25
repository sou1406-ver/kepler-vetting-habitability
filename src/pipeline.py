import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier

from config import MAX_MISSING_FRACTION, SEED


class Measurements(TransformerMixin, BaseEstimator):
    def __init__(self, feature_names, log1p_columns, max_missing=MAX_MISSING_FRACTION):
        self.feature_names = feature_names
        self.log1p_columns = log1p_columns
        self.max_missing = max_missing

    def _logged(self, x):
        values = np.array(x, dtype=float, copy=True)
        values[~np.isfinite(values)] = np.nan
        to_log = values[:, self.log_indices_]
        to_log[to_log < 0] = np.nan
        values[:, self.log_indices_] = np.log1p(to_log)
        return values

    def fit(self, x, y=None):
        self.log_indices_ = [index for index, name in enumerate(self.feature_names) if name in self.log1p_columns]
        self.keep_ = np.isnan(self._logged(x)).mean(axis=0) <= self.max_missing
        if not self.keep_.any():
            raise ValueError("All features exceeded the missing-value limit.")
        return self

    def transform(self, x):
        check_is_fitted(self, "keep_")
        return self._logged(x)[:, self.keep_]


class FoldWeightedXGBClassifier(XGBClassifier):
    def fit(self, X, y, **kwargs):
        negatives, positives = np.bincount(y, minlength=2)
        self.set_params(scale_pos_weight=float(negatives / positives))
        return super().fit(X, y, **kwargs)


def model_specs():
    return {
        "Dummy": (DummyClassifier(random_state=SEED), {"strategy": ["most_frequent", "stratified"]}),
        "Logistic Regression": (
            LogisticRegression(class_weight="balanced", max_iter=1000),
            {"C": [0.01, 0.1, 1, 10]},
        ),
        "SVM": (
            SVC(class_weight="balanced", cache_size=256),
            {"C": [0.1, 1, 10], "gamma": ["scale", 0.01, 0.1]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=SEED, n_jobs=1),
            {"max_features": ["sqrt", 0.5], "min_samples_leaf": [1, 5, 20]},
        ),
        "XGBoost": (
            FoldWeightedXGBClassifier(
                subsample=0.8, colsample_bytree=0.8, tree_method="hist", random_state=SEED, n_jobs=1,
            ),
            {"n_estimators": [300, 800], "max_depth": [3, 6], "learning_rate": [0.05, 0.1]},
        ),
    }


def build_pipeline(name, estimator, feature_names, log1p_columns, add_indicator=True):
    steps = [("measurements", Measurements(feature_names, log1p_columns))]
    if name != "XGBoost":
        steps.append(("impute", SimpleImputer(strategy="median", add_indicator=add_indicator and name != "Dummy")))
    if name in {"Logistic Regression", "SVM"}:
        steps.append(("scale", StandardScaler()))
    return Pipeline([*steps, ("model", estimator)])
