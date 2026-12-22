"""Validation-only model selection for TCE DR24."""

import json
import time
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from common import SEED, load_run, parser, save, versions, write_csv
from features import evaluation_array, has_transit, training_arrays
from flaml import AutoML
from flaml.automl.training_log import training_log_reader
from learners import CUSTOM_HP, ESTIMATOR_LIST, LEARNERS, restore
from metrics import binary_metrics, select_f1_threshold
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from threadpoolctl import threadpool_limits


def validation_objective(
    x_val,
    y_val,
    estimator,
    labels,
    x_train,
    y_train,
    weight_val=None,
    weight_train=None,
    config=None,
    groups_val=None,
    groups_train=None,
    selection_metric="average_precision",
):
    """FLAML tối thiểu hóa loss = 1 - metric (threshold chọn trên validation)."""
    started = time.perf_counter()
    probability = estimator.predict_proba(x_val)[:, list(estimator.classes_).index(1)]
    pred_time = (time.perf_counter() - started) / len(y_val)
    tuned = binary_metrics(y_val, probability, select_f1_threshold(y_val, probability))
    metrics = {"val_" + k: v for k, v in tuned.items()}
    metrics.update(val_f1_at_0_5=binary_metrics(y_val, probability, 0.5)["f1"], pred_time=pred_time)
    return 1.0 - tuned[selection_metric], metrics


def read_search_history(log_path):
    rows = []
    with training_log_reader(str(log_path)) as reader:
        for r in reader.records():
            m = r.logged_metric
            rows.append(
                dict(
                    trial=r.record_id,
                    model=r.learner,
                    validation_loss=r.validation_loss,
                    seconds=r.trial_time,
                    elapsed_seconds=r.wall_clock_time,
                    train_rows=r.sample_size,
                    config=json.dumps(r.config, sort_keys=True),
                    **(m if isinstance(m, dict) else {}),
                )
            )
    if not rows:
        raise RuntimeError("Chưa có trial hoàn tất; hãy tăng TIME_BUDGET_SECONDS.")
    history = pd.DataFrame(rows)
    board = history.sort_values("validation_loss", kind="stable").reset_index(drop=True)
    board.insert(0, "rank", np.arange(1, len(board) + 1))
    return history, board


def baselines(x, y, xv, yv, jobs):
    # LazyPredict displays weighted F1 and hard-label AUC. Recompute from fitted pipelines.
    from catboost import CatBoostClassifier as CatBoost
    from lazypredict.Supervised import CLASSIFIERS, LazyClassifier

    class CatBoostClassifier(CatBoost):
        def __init__(self, **kw):
            super().__init__(
                verbose=False, allow_writing_files=False, thread_count=jobs, random_seed=SEED, **kw
            )

    classifiers = [cls for _, cls in CLASSIFIERS] + [CatBoostClassifier]
    lazy = LazyClassifier(classifiers=classifiers, random_state=SEED, ignore_warnings=True)
    lazy.fit(x, xv, y, yv)
    rows = []
    for cls in classifiers:
        name = cls.__name__
        pipe = lazy.models.get(name)
        row = dict(
            model=name,
            status="ok",
            f1_pc=None,
            average_precision=None,
            roc_auc=None,
            balanced_accuracy=None,
            score_type=None,
        )
        if pipe is None:
            row["status"] = "fit failed in LazyPredict"
        else:
            pred = pipe.predict(xv)
            row.update(
                f1_pc=f1_score(yv, pred, average="binary", zero_division=0),
                balanced_accuracy=balanced_accuracy_score(yv, pred),
            )
            if hasattr(pipe, "predict_proba"):
                score = pipe.predict_proba(xv)[:, list(pipe.classes_).index(1)]
                row["score_type"] = "probability"
            elif hasattr(pipe, "decision_function"):
                score = pipe.decision_function(xv)
                row["score_type"] = "decision_function"
            else:
                row["status"] = "no continuous scores"
                rows.append(row)
                continue
            if np.isfinite(score).all():
                row.update(
                    average_precision=average_precision_score(yv, score), roc_auc=roc_auc_score(yv, score)
                )
            else:
                row["status"] = "non-finite ranking scores"
        rows.append(row)
    if not lazy.models:
        raise RuntimeError("No LazyPredict baseline fitted")
    return rows


def main(argv=None):
    p = parser(__doc__)
    p.add_argument("--time-budget", type=int, default=3600)
    p.add_argument("--n-jobs", type=int, default=4)
    args = p.parse_args(argv)
    if min(args.n_jobs, args.time_budget) < 1:
        p.error("Use positive values for budget and jobs")
    out = args.results_dir
    out.mkdir(exist_ok=True, parents=True)
    frozen = out / "frozen_policy.json"
    for path in (frozen, out / "lazypredict_models.csv", out / "validation_leaderboard.csv"):
        if path.exists():
            raise FileExistsError(path)
    data, idx, hashes = load_run(args)
    transit = has_transit(data)
    x_train, y_train = training_arrays(data, idx["train"], transit)
    va = idx["validation"]
    x_validation = evaluation_array(data, va, transit)
    y_validation = data["y"][va]
    with threadpool_limits(limits=args.n_jobs):
        baseline = baselines(x_train, y_train, x_validation, y_validation, args.n_jobs)
    with TemporaryDirectory() as tmp, threadpool_limits(limits=args.n_jobs):
        log_path = Path(tmp) / "flaml.jsonl"
        automl = AutoML()
        for name, learner in LEARNERS.items():
            automl.add_learner(name, learner)
        automl.fit(
            X_train=x_train,
            y_train=y_train,
            X_val=x_validation,
            y_val=y_validation,
            task="classification",
            eval_method="holdout",
            metric=partial(validation_objective, selection_metric="f1"),
            estimator_list=ESTIMATOR_LIST,
            time_budget=args.time_budget,
            max_iter=100000,
            n_jobs=args.n_jobs,
            seed=SEED,
            sample=False,
            auto_augment=False,
            retrain_full=False,
            ensemble=False,
            skip_transform=True,
            model_history=False,
            n_concurrent_trials=1,
            custom_hp=CUSTOM_HP,
            mlflow_logging=False,
            log_file_name=str(log_path),
            log_type="all",
            append_log=False,
            verbose=1,
        )
        if automl.model is None:
            raise RuntimeError("No completed trial")
        model = automl.model.estimator
        prob = model.predict_proba(x_validation)[:, list(model.classes_).index(1)]
        threshold = select_f1_threshold(y_validation, prob)
        history, board = read_search_history(log_path)
        params = {k: v.item() if isinstance(v, np.generic) else v for k, v in model.get_params().items()}
        missing = [k for k, v in params.items() if isinstance(v, float) and np.isnan(v)]
        policy = dict(
            **hashes,
            versions=versions(),
            seed=SEED,
            n_jobs=args.n_jobs,
            model=automl.best_estimator,
            parameters={k: v for k, v in params.items() if k not in missing},
            nan_parameters=missing,
            threshold=threshold,
            threshold_source="maximum validation PC F1, ties nearest 0.5",
            selection_metric="validation_f1_pc",
            time_budget=args.time_budget,
            estimators=ESTIMATOR_LIST,
            validation=binary_metrics(y_validation, prob, threshold),
            transit_features=transit,
            augmentation="reverse both views on train only",
            refit="train only",
            positive="PC",
            trials=len(history),
        )
        policy["class"] = type(model).__name__
        restore(policy)
        json.dumps(policy, allow_nan=False)
    write_csv(out / "lazypredict_models.csv", baseline, hashes)
    board.assign(**hashes).to_csv(out / "validation_leaderboard.csv", index=False, mode="x")
    save(frozen, policy)
    print(policy["model"], threshold, policy["validation"])


if __name__ == "__main__":
    main()
