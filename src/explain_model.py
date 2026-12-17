"""Explain the frozen Kepler classifier without updating the evaluation artifacts."""
import hashlib
from importlib.metadata import version
from pathlib import Path

import numpy as np
import shap
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits

from audit_columns import load_training_data
from config import FEATURE_GROUPS, LABEL_COLUMN, LABELS, SEED
from evaluate_screening import csv_rows, environment, matrix, model_from, read_json, write_json
from habitable_zone import write_rows

RESULTS = Path("results")
REPORT = RESULTS / "report"
SPLIT = Path("data/splits/cv_folds.json")


def holdout(policy):
    split = read_json(SPLIT)
    digest = hashlib.sha256(SPLIT.read_text(encoding="utf-8").encode()).hexdigest()
    if digest != policy["split_sha256"] or split["source_sha256"] != policy["source_sha256"]:
        raise ValueError("Frozen split or snapshot mismatch.")
    source = Path("data/raw") / split["source_file"]
    _, train, _ = load_training_data(source, split)
    catalog = csv_rows(source)
    test = [catalog[i] for i in split["test_indices"]]
    rows = csv_rows(RESULTS / "kepler_test_predictions.csv")
    predictions = {r["object_id"]: r for r in rows}
    ids = [r["kepoi_name"] for r in test]
    if len(ids) != len(rows) or len(predictions) != len(rows) or set(ids) != predictions.keys():
        raise ValueError("Expected one saved prediction per test KOI.")
    return train, test, [predictions[key] for key in ids]


def main():
    policy = read_json(RESULTS / "frozen_policy.json")
    train, test, predictions = holdout(policy)
    features = tuple(policy["features"])
    groups = {name: group for group, names in FEATURE_GROUPS.items() for name in names}
    if features != tuple(groups):
        raise ValueError("Frozen feature order differs from FEATURE_GROUPS.")
    y = np.asarray([LABELS[row[LABEL_COLUMN]] for row in train])
    x_test = matrix(test, features)
    y_test = np.asarray([LABELS[row[LABEL_COLUMN]] for row in test])
    saved = np.asarray([float(row["screening_score"]) for row in predictions])
    with threadpool_limits(limits=1):
        model = model_from(policy, features).fit(matrix(train, features), y)
        scores = model.predict_proba(x_test)[:, 1]
        delta = float(np.max(np.abs(scores - saved)))
        print(f"Maximum score difference: {delta}", flush=True)
        # Measurements keeps the input order but can drop sparse columns during fit.
        kept = model.named_steps["measurements"].keep_
        transformed = model[:-1].transform(x_test)
        explanation = shap.TreeExplainer(model.named_steps["model"])(transformed)
        values = np.zeros_like(x_test)
        values[:, kept] = explanation.values
        data = np.full_like(x_test, np.nan)
        data[:, kept] = transformed
        margin = explanation.base_values + values.sum(axis=1)
        np.testing.assert_allclose(1 / (1 + np.exp(-margin)), scores, atol=1e-5)
        perm = permutation_importance(model, x_test, y_test, scoring="average_precision",
                                      n_repeats=20, random_state=SEED, n_jobs=1)

    importance = np.abs(values).mean(axis=0)
    rows = [
        {"feature": name, "group": groups[name], "mean_abs_shap": float(importance[i]),
         "perm_importance_mean": float(perm.importances_mean[i]),
         "perm_importance_std": float(perm.importances_std[i])}
        for i, name in enumerate(features)
    ]
    rows.sort(key=lambda r: -r["mean_abs_shap"])
    totals = []
    for group in FEATURE_GROUPS:
        total = sum(r["mean_abs_shap"] for r in rows if r["group"] == group)
        totals.append({"group": group, "sum_mean_abs_shap": total,
                       "share_pct": round(100 * total / float(importance.sum()), 4)})
    REPORT.mkdir(exist_ok=True)
    write_rows(REPORT / "feature_importance.csv", rows, tuple(rows[0]))
    write_rows(REPORT / "group_importance.csv", totals, tuple(totals[0]))
    np.savez_compressed(REPORT / "shap_test.npz", features=features, values=values, data=data,
                        object_id=[r["kepoi_name"] for r in test])
    write_json(REPORT / "explain_summary.json", {
        "top_10": rows[:10], "group_share_pct": {r["group"]: r["share_pct"] for r in totals},
        "max_abs_score_error": delta, "matches_within_1e_6": delta <= 1e-6,
        "test_rows": len(test), "retained_features": int(kept.sum()),
        "versions": {**environment(), "shap": version("shap"), "matplotlib": version("matplotlib")},
    })


if __name__ == "__main__":
    main()
