"""Repeat the part 1 evaluation over many star-grouped splits, with frozen hyperparameters."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import t as student
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from audit_columns import numeric_values
from config import FEATURE_GROUPS, GROUP_COLUMN, LABEL_COLUMN, LABELS, LOG1P_CANDIDATES, N_SPLITS, SEED
from pipeline import build_pipeline, model_specs

REPEAT_SEEDS = (0, 1, 2, 3, 4)
FRACTIONS = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
CURVE_DRAWS = 3
BOOTSTRAPS = 2000
MODELS = ("XGBoost", "Random Forest", "SVM", "Logistic Regression")
ALL = tuple(name for group in FEATURE_GROUPS.values() for name in group)
WITHOUT_G4 = tuple(name for key, group in FEATURE_GROUPS.items() if key != "G4" for name in group)


def make_model(name, choice, features):
    estimator = clone(model_specs()[name][0]).set_params(**choice["best_parameters_by_model"][name])
    return build_pipeline(name, estimator, features, LOG1P_CANDIDATES)


def fit_scores(name, choice, features, x, y, fit, parts):
    columns = [ALL.index(feature) for feature in features]
    with threadpool_limits(limits=1):
        model = make_model(name, choice, features).fit(x[fit][:, columns], y[fit])
        rows = []
        for part in parts:
            values = x[part][:, columns]
            scores = model.decision_function(values) if name == "SVM" else model.predict_proba(values)[:, 1]
            rows.append({"f1": f1_score(y[part], model.predict(values)), "ap": average_precision_score(y[part], scores)})
    return rows


def corrected_t(differences, test_train_ratio):
    """Nadeau and Bengio (2003): widen the variance because repeated splits share training data."""
    d = np.asarray(differences)
    error = np.sqrt((1 / d.size + test_train_ratio) * d.var(ddof=1))
    margin = student.ppf(0.975, d.size - 1) * error
    return {"mean": d.mean(), "ci95": [d.mean() - margin, d.mean() + margin],
            "p_value": 2 * student.sf(abs(d.mean() / error), d.size - 1), "wins": int((d > 0).sum()), "splits": d.size}


def repeated_splits(x, y, stars, choice, jobs):
    splits = [(seed, fold, fit, test) for seed in REPEAT_SEEDS for fold, (fit, test) in enumerate(
        StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed).split(x, y, stars), start=1)]
    variants = [(name, name, ALL) for name in MODELS] + [("XGBoost without G4", "XGBoost", WITHOUT_G4)]
    tasks = [(label, name, features, split) for split in splits for label, name, features in variants]
    output = Parallel(n_jobs=jobs)(delayed(fit_scores)(name, choice, features, x, y, split[2], [split[3]])
                                   for _, name, features, split in tasks)
    rows = [{"variant": label, "seed": split[0], "fold": split[1], **scores[0]}
            for (label, _, _, split), scores in zip(tasks, output)]
    values = {label: np.array([r["f1"] for r in rows if r["variant"] == label]) for label, _, _ in variants}
    ap = {label: np.array([r["ap"] for r in rows if r["variant"] == label]) for label, _, _ in variants}
    ratio = 1 / (N_SPLITS - 1)
    return rows, {
        "variants": {k: {"f1_mean": v.mean(), "f1_std": v.std(ddof=1), "f1_min": v.min(), "f1_max": v.max(),
                         "f1_mean_by_seed": v.reshape(len(REPEAT_SEEDS), -1).mean(axis=1).tolist(),
                         "ap_mean": ap[k].mean(), "ap_std": ap[k].std(ddof=1)} for k, v in values.items()},
        "xgboost_minus": {k: corrected_t(values["XGBoost"] - v, ratio) for k, v in values.items() if k != "XGBoost"},
    }


def learning_curve(x, y, stars, folds, choice, jobs):
    rng = np.random.default_rng(SEED)
    tasks = []
    for fit, validation in folds:
        for draw in range(CURVE_DRAWS):
            order = rng.permutation(np.unique(stars[fit]))
            for fraction in FRACTIONS:
                if fraction == 1 and draw:
                    continue
                chosen = fit[np.isin(stars[fit], order[:round(fraction * order.size)])]
                tasks += [(name, fraction, chosen, validation) for name in ("XGBoost", "Logistic Regression")]
    output = Parallel(n_jobs=jobs)(delayed(fit_scores)(name, choice, ALL, x, y, chosen, [chosen, validation])
                                   for name, _, chosen, validation in tasks)
    result = []
    for name in ("XGBoost", "Logistic Regression"):
        for fraction in FRACTIONS:
            picked = [(len(t[2]), o) for t, o in zip(tasks, output) if t[:2] == (name, fraction)]
            train, valid = (np.array([o[i]["f1"] for _, o in picked]) for i in (0, 1))
            result.append({"model": name, "fraction": fraction, "signals": float(np.mean([n for n, _ in picked])),
                           "train_f1": train.mean(), "validation_f1": valid.mean(), "validation_std": valid.std(ddof=1)})
    return result


def official_test(x, y, stars, train, test, names, choice, frozen):
    """Paired star bootstrap between the frozen XGBoost labels and a Random Forest fitted on the same training set."""
    model = make_model("Random Forest", choice, ALL).set_params(model__n_jobs=-1).fit(x[train], y[train])
    forest = model.predict(x[test])
    boost = np.array([frozen[names[i]] > 0.5 for i in test]).astype(int)
    truth = y[test]
    unique, inverse = np.unique(stars[test], return_inverse=True)
    members = [np.flatnonzero(inverse == j) for j in range(unique.size)]
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(BOOTSTRAPS):
        i = np.concatenate([members[j] for j in rng.integers(unique.size, size=unique.size)])
        draws.append(f1_score(truth[i], boost[i]) - f1_score(truth[i], forest[i]))
    return {"signals": len(test), "xgboost_f1": f1_score(truth, boost), "random_forest_f1": f1_score(truth, forest),
            "difference": f1_score(truth, boost) - f1_score(truth, forest),
            "difference_ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "only_xgboost_correct": int(((boost == truth) & (forest != truth)).sum()),
            "only_random_forest_correct": int(((boost != truth) & (forest == truth)).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=Path("data/splits/cv_folds.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    split = json.loads(args.split.read_text(encoding="utf-8"))
    choice = json.loads((args.results_dir / "experiment_a_selection.json").read_text(encoding="utf-8"))
    if choice["source_sha256"] != split["source_sha256"]:
        raise ValueError("The selection and split refer to different source files.")
    with (args.raw_dir / split["source_file"]).open(encoding="utf-8-sig", newline="") as source:
        catalog = list(csv.DictReader(source))
    kept = [i for i, row in enumerate(catalog) if row[LABEL_COLUMN] in LABELS]
    position = {index: n for n, index in enumerate(kept)}
    rows = [catalog[i] for i in kept]
    x = np.column_stack([numeric_values(rows, name) for name in ALL])
    y = np.array([LABELS[row[LABEL_COLUMN]] for row in rows])
    stars = np.array([int(row[GROUP_COLUMN]) for row in rows])
    names = [row["kepoi_name"] for row in rows]

    def locate(indices):
        return np.array([position[i] for i in indices])

    folds = [(locate(f["train_indices"]), locate(f["validation_indices"])) for f in split["cv_folds"]]
    with (args.results_dir / "kepler_test_predictions.csv").open(encoding="utf-8", newline="") as source:
        frozen = {row["object_id"]: float(row["screening_score"]) for row in csv.DictReader(source)}

    details, repeated = repeated_splits(x, y, stars, choice, args.jobs)
    report = {
        "source_sha256": split["source_sha256"], "signals": len(y), "stars": int(np.unique(stars).size),
        "repeat_seeds": REPEAT_SEEDS, "hyperparameters": "frozen from Experiment A, not tuned again",
        "repeated_splits": repeated,
        "learning_curve": learning_curve(x, y, stars, folds, choice, args.jobs),
        "official_test": official_test(x, y, stars, locate(split["train_indices"]), locate(split["test_indices"]),
                                       names, choice, frozen),
    }
    (args.results_dir / "robustness.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.results_dir / "robustness_splits.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
