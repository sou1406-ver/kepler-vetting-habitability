"""Search spaces and custom classifiers from auto_ml.ipynb."""

import numpy as np
from flaml import tune
from flaml.automl.model import SKLearnEstimator
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import RidgeClassifier, RidgeClassifierCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ESTIMATOR_LIST = ["lgbm", "xgboost", "ridge", "ridge_cv", "lda"]

CUSTOM_HP = {
    "lgbm": {
        "n_estimators": {"domain": tune.lograndint(100, 3000), "init_value": 300, "low_cost_init_value": 100},
        "num_leaves": {"domain": tune.lograndint(4, 256), "init_value": 15, "low_cost_init_value": 4},
        "min_child_samples": {"domain": tune.lograndint(5, 100), "init_value": 20},
        "learning_rate": {"domain": tune.loguniform(0.01, 0.3), "init_value": 0.1},
        "log_max_bin": {"domain": tune.lograndint(5, 9), "init_value": 8},
        "colsample_bytree": {"domain": tune.uniform(0.1, 0.8), "init_value": 0.3},
        "reg_alpha": {"domain": tune.loguniform(1e-3, 10), "init_value": 1e-3},
        "reg_lambda": {"domain": tune.loguniform(1e-2, 100), "init_value": 1.0},
    },
    "xgboost": {
        "n_estimators": {"domain": tune.lograndint(100, 3000), "init_value": 300, "low_cost_init_value": 100},
        "max_leaves": {"domain": tune.lograndint(4, 256), "init_value": 15, "low_cost_init_value": 4},
        "min_child_weight": {"domain": tune.loguniform(0.5, 20), "init_value": 1.0},
        "learning_rate": {"domain": tune.loguniform(0.01, 0.3), "init_value": 0.1},
        "subsample": {"domain": tune.uniform(0.5, 1.0), "init_value": 0.8},
        "colsample_bytree": {"domain": tune.uniform(0.1, 0.8), "init_value": 0.3},
        "colsample_bylevel": {"domain": tune.uniform(0.3, 1.0), "init_value": 1.0},
        "reg_alpha": {"domain": tune.loguniform(1e-3, 10), "init_value": 1e-3},
        "reg_lambda": {"domain": tune.loguniform(1e-2, 100), "init_value": 1.0},
    },
}


def sigmoid_proba(score):
    """Đổi decision_function sang (0,1). Giữ nguyên thứ hạng, KHÔNG phải xác suất đã hiệu chỉnh."""
    p = 1.0 / (1.0 + np.exp(-np.clip(score, -30, 30)))
    return np.column_stack([1 - p, p])


def mirror_groups(X):
    """Gộp mẫu gốc và bản đảo chiều vào cùng nhóm (dựa trên 2001 điểm global view),
    đúng cả khi FLAML đã xáo trộn thứ tự train."""
    ids = {}
    return np.array([ids.setdefault(min(r[:2001].tobytes(), r[:2001][::-1].tobytes()), len(ids)) for r in X])


class RidgeModel(ClassifierMixin, BaseEstimator):
    def __init__(self, alpha=1.0, class_weight=None):
        self.alpha, self.class_weight = alpha, class_weight

    def _make(self, X, y):
        return RidgeClassifier(alpha=self.alpha, class_weight=self.class_weight)

    def fit(self, X, y, **_):
        self.pipe_ = make_pipeline(StandardScaler(), self._make(X, y)).fit(X, y)
        self.classes_ = self.pipe_.classes_
        return self

    def predict_proba(self, X):
        return sigmoid_proba(self.pipe_.decision_function(X))

    def predict(self, X):
        return self.pipe_.predict(X)


class RidgeCVModel(RidgeModel):
    """RidgeClassifierCV tự chọn alpha bằng CV; FLAML chỉ tìm dải alpha và class_weight."""

    def __init__(self, log_alpha_center=2.0, class_weight=None):
        self.log_alpha_center, self.class_weight = log_alpha_center, class_weight

    def _make(self, X, y):
        cv = list(GroupKFold(n_splits=5).split(X, y, mirror_groups(X)))
        alphas = np.logspace(self.log_alpha_center - 1, self.log_alpha_center + 1, 5)
        return RidgeClassifierCV(
            alphas=alphas, cv=cv, scoring="average_precision", class_weight=self.class_weight
        )


class LDAModel(RidgeModel):
    def __init__(self, shrinkage=0.1):
        self.shrinkage = shrinkage

    def _make(self, X, y):
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage=self.shrinkage)

    def predict_proba(self, X):
        return self.pipe_.predict_proba(X)


class CustomLearner(SKLearnEstimator):
    wrapper = None

    def __init__(self, task="binary", **config):
        super().__init__(task, **config)
        self.estimator_class = self.wrapper

    def config2params(self, config):
        params = super().config2params(config)
        params.pop("n_jobs", None)  # số luồng do threadpool_limits quản lý
        return params


CLASS_WEIGHT = {"domain": tune.choice([None, "balanced"]), "init_value": None}


class RidgeLearner(CustomLearner):
    wrapper = RidgeModel

    @classmethod
    def search_space(cls, **_):
        return {
            "alpha": {"domain": tune.loguniform(1e-2, 1e5), "init_value": 100.0},
            "class_weight": CLASS_WEIGHT,
        }


class RidgeCVLearner(CustomLearner):
    wrapper = RidgeCVModel

    @classmethod
    def search_space(cls, **_):
        return {
            "log_alpha_center": {"domain": tune.uniform(0.0, 4.0), "init_value": 2.0},
            "class_weight": CLASS_WEIGHT,
        }


class LDALearner(CustomLearner):
    wrapper = LDAModel

    @classmethod
    def search_space(cls, **_):
        return {"shrinkage": {"domain": tune.loguniform(1e-3, 1.0), "init_value": 0.1}}


LEARNERS = {"ridge": RidgeLearner, "ridge_cv": RidgeCVLearner, "lda": LDALearner}


def restore(policy):
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    classes = {
        cls.__name__: cls for cls in (XGBClassifier, LGBMClassifier, RidgeModel, RidgeCVModel, LDAModel)
    }
    params = dict(policy["parameters"])
    for key in policy["nan_parameters"]:
        params[key] = np.nan
    return classes[policy["class"]](**params)
