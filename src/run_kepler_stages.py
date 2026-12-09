import argparse
import csv
import json
from collections import Counter
from math import ceil
from pathlib import Path

import numpy as np
from joblib import parallel_config
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from threadpoolctl import threadpool_limits

from audit_columns import load_training_data, numeric_values
from config import FEATURE_GROUPS, GROUP_COLUMN, LABEL_COLUMN, LABELS, LOG1P_CANDIDATES, SEED
from habitable_zone import run_assessment, write_rows
from pipeline import build_pipeline, model_specs


RETENTION_TARGET = 0.99


def score_limits(y, scores):
    confirmed = np.sort(scores[y == LABELS["CONFIRMED"]])
    false_positives = np.sort(scores[y == LABELS["FALSE POSITIVE"]])
    upper = confirmed[ceil(RETENTION_TARGET * confirmed.size) - 1]
    lower = false_positives[false_positives.size - ceil(RETENTION_TARGET * false_positives.size)]
    return float(min(lower, 0.5)), float(max(upper, 0.5))


def queue(scores, limits):
    lower, upper = limits
    return np.select(
        [scores < lower, scores > upper],
        ["prioritize_follow_up", "flag_likely_false_positive"],
        default="manual_review",
    )


def calibrate(model, x, y, stars, jobs):
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    cv = list(splitter.split(x, y, groups=stars))
    scores = cross_val_predict(model, x, y, cv=cv, method="predict_proba", n_jobs=jobs)[:, 1]
    return score_limits(y, scores)


def evaluate_policy(model, x, y, stars, cv, jobs):
    oof = np.full(len(y), np.nan)
    decisions = np.full(len(y), "", dtype="U32")
    details = []
    for number, (fit, validation) in enumerate(cv, start=1):
        limits = calibrate(model, x[fit], y[fit], stars[fit], jobs)
        fitted = clone(model).fit(x[fit], y[fit])
        scores = fitted.predict_proba(x[validation])[:, 1]
        oof[validation] = scores
        decisions[validation] = queue(scores, limits)
        details.append({"fold": number, "follow_up_below": limits[0], "flag_above": limits[1]})
    if not np.isfinite(oof).all():
        raise ValueError("Saved CV does not cover the full training set.")
    return oof, decisions, details


def main():
    parser = argparse.ArgumentParser(description="Run Kepler screening and join its outputs to the physical shortlist.")
    parser.add_argument("--split", type=Path, default=Path("data/splits/cv_folds.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    split = json.loads(args.split.read_text(encoding="utf-8"))
    audit = json.loads((args.results_dir / "audit_summary.json").read_text(encoding="utf-8"))
    choice = json.loads((args.results_dir / "experiment_a_selection.json").read_text(encoding="utf-8"))
    if any(report["source_sha256"] != split["source_sha256"] for report in (audit, choice)):
        raise ValueError("Both stages must use the same Kepler catalog snapshot.")
    source = args.raw_dir / split["source_file"]
    _, train, cv = load_training_data(source, split)
    with source.open(encoding="utf-8-sig", newline="") as handle:
        catalog = list(csv.DictReader(handle))
    candidate = [row for row in catalog if row[LABEL_COLUMN] == "CANDIDATE"]
    features = tuple(name for group in FEATURE_GROUPS.values() for name in group)
    x = np.column_stack([numeric_values(train, name) for name in features])
    x_candidate = np.column_stack([numeric_values(candidate, name) for name in features])
    y = np.asarray([LABELS[row[LABEL_COLUMN]] for row in train])
    stars = np.asarray([int(row[GROUP_COLUMN]) for row in train])
    estimator = model_specs()["XGBoost"][0].set_params(**choice["best_parameters_by_model"]["XGBoost"])
    model = build_pipeline("XGBoost", estimator, features, LOG1P_CANDIDATES)

    with parallel_config(backend="threading"), threadpool_limits(limits=1):
        oof, decision, folds = evaluate_policy(model, x, y, stars, cv, args.jobs)
        limits = score_limits(y, oof)
        model.fit(x, y)
        candidate_scores = model.predict_proba(x_candidate)[:, 1]
        candidate_decisions = queue(candidate_scores, limits)

    fields = ("screening_score", "screening_action", "screening_evidence")
    training_outputs = {
        row["kepoi_name"]: dict(zip(fields, (float(score), action, "training_out_of_fold")))
        for row, score, action in zip(train, oof, decision)
    }
    candidate_outputs = {
        row["kepoi_name"]: dict(zip(fields, (float(score), action, "unresolved_candidate")))
        for row, score, action in zip(candidate, candidate_scores, candidate_decisions)
    }
    run_assessment(split, args.raw_dir, args.results_dir)
    with (args.results_dir / "kepler_habitable_zone.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        metadata = ("kepoi_name", GROUP_COLUMN, "kepler_name")
        habitat_fields = tuple(field for field in reader.fieldnames if field not in metadata)
        physical = {row["kepoi_name"]: {field: row[field] for field in habitat_fields} for row in reader}
    if physical.keys() != {row["kepoi_name"] for row in catalog if row[LABEL_COLUMN] == "CONFIRMED"}:
        raise ValueError("Physical assessment rows do not match the confirmed catalog objects.")
    combined = []
    for row in catalog:
        name = row["kepoi_name"]
        combined.append({
            **{field: row[field] for field in (*metadata, LABEL_COLUMN)},
            **training_outputs.get(name, candidate_outputs.get(name, {})),
            **physical.get(name, {}),
        })
    write_rows(args.results_dir / "kepler_two_stage_catalog.csv", combined,
               (*metadata, LABEL_COLUMN, *fields, *habitat_fields))
    summary = {
        "source_sha256": split["source_sha256"],
        "target_retention_per_class": RETENTION_TARGET,
        "cv_policy_by_catalog_class": {name: dict(Counter(decision[y == code])) for name, code in LABELS.items()},
        "cv_thresholds": folds,
        "candidate_thresholds": {"follow_up_below": limits[0], "flag_above": limits[1]},
        "unresolved_candidate_queue": dict(Counter(candidate_decisions)),
        "physical_assessment_catalog_class": "CONFIRMED",
        "physical_assessments_total": len(physical),
        "official_test_signals_without_predictions": len(split["test_indices"]),
    }
    (args.results_dir / "kepler_two_stage_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
