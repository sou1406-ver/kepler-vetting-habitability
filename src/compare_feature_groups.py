import argparse
import csv
import json
from math import ceil
from pathlib import Path

import numpy as np
from joblib import parallel_config
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict, cross_validate
from threadpoolctl import threadpool_limits

from audit_columns import load_training_data, numeric_values
from compare_models import SCORING
from config import FEATURE_GROUPS, GROUP_COLUMN, LABEL_COLUMN, LABELS, LOG1P_CANDIDATES, SEED
from pipeline import build_pipeline, model_specs


GROUP_COMBINATIONS = {
    "B1": ("G1",),
    "B2": ("G2",),
    "B3": ("G1", "G2"),
    "B4": ("G1", "G2", "G3"),
    "B5": ("G1", "G2", "G3", "G4"),
}
TARGET_CONFIRMED_RETENTION = 0.95
LOW_SNR_QUANTILE = 0.25


def model_for(name, combination, measurements, log_columns, parameters):
    groups = GROUP_COMBINATIONS[combination]
    features = tuple(name for group in groups for name in FEATURE_GROUPS[group])
    x = np.column_stack([measurements[feature] for feature in features])
    estimator = model_specs()[name][0].set_params(**parameters[name])
    return x, build_pipeline(name, estimator, features, log_columns)


def compare_groups(names, measurements, log_columns, parameters, y, cv, jobs):
    for name in names:
        for combination, groups in GROUP_COMBINATIONS.items():
            x, model = model_for(name, combination, measurements, log_columns, parameters)
            scores = cross_validate(model, x, y, cv=cv, scoring=SCORING, n_jobs=jobs, error_score="raise")
            row = {"model": name, "combination": combination, "groups": "+".join(groups)}
            for metric in SCORING:
                values = scores[f"test_{metric}"]
                row[f"{metric}_mean"] = float(values.mean())
                row[f"{metric}_std"] = float(values.std())
                for number, value in enumerate(values, start=1):
                    row[f"{metric}_fold_{number}"] = float(value)
            print(f"{name} {combination}: F1={row['f1_mean']:.4f}", flush=True)
            yield row


def threshold_for_retention(scores, labels):
    confirmed = np.sort(scores[labels == LABELS["CONFIRMED"]])
    if not len(confirmed):
        raise ValueError("Threshold calibration needs confirmed signals in the low-SNR cohort.")
    # Flag only scores strictly above this cutoff, so ties favor retaining the signal.
    return float(confirmed[ceil(TARGET_CONFIRMED_RETENTION * len(confirmed)) - 1])


def positive_scores(output):
    return output[:, 1] if output.ndim == 2 else output


def evaluate_screening(name, measurements, log_columns, parameters, rows, y, cv, jobs):
    snr = measurements["koi_model_snr"]
    groups = np.asarray([int(row[GROUP_COLUMN]) for row in rows])
    is_dr25 = np.asarray([row["koi_tce_delivname"] == "q1_q17_dr25_tce" for row in rows])
    eligible = is_dr25 & np.isfinite(snr)
    for combination in ("B1", "B4", "B5"):
        x, model = model_for(name, combination, measurements, log_columns, parameters)
        method = "predict_proba" if hasattr(model, "predict_proba") else "decision_function"
        for number, (fit, validation) in enumerate(cv, start=1):
            fit = np.asarray(fit)
            validation = np.asarray(validation)
            fit = fit[eligible[fit]]
            validation = validation[eligible[validation]]
            snr_cutoff = float(np.quantile(snr[fit], LOW_SNR_QUANTILE))
            low_snr_fit = snr[fit] <= snr_cutoff
            validation = validation[snr[validation] <= snr_cutoff]

            inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
            calibration_splits = list(inner.split(x[fit], y[fit], groups[fit]))
            for inner_fit, inner_validation in calibration_splits:
                if not set(groups[fit[inner_fit]]).isdisjoint(groups[fit[inner_validation]]):
                    raise ValueError("Calibration folds share a target star.")
            calibration_scores = positive_scores(cross_val_predict(
                model, x[fit], y[fit], cv=calibration_splits, method=method, n_jobs=jobs,
            ))
            threshold = threshold_for_retention(calibration_scores[low_snr_fit], y[fit][low_snr_fit])
            fitted = clone(model).fit(x[fit], y[fit])
            flagged = positive_scores(getattr(fitted, method)(x[validation])) > threshold
            confirmed = y[validation] == LABELS["CONFIRMED"]
            if not confirmed.any() or confirmed.all():
                raise ValueError(f"Low-SNR validation fold {number} must contain both classes.")
            retained = int(np.count_nonzero(confirmed & ~flagged))
            caught = int(np.count_nonzero(~confirmed & flagged))
            row = {
                "model": name,
                "combination": combination,
                "fold": number,
                "snr_cutoff": snr_cutoff,
                "confirmed_retention_target": TARGET_CONFIRMED_RETENTION,
                "threshold": threshold,
                "confirmed_total": int(confirmed.sum()),
                "confirmed_retained": retained,
                "false_positive_total": int((~confirmed).sum()),
                "false_positive_flagged": caught,
                "confirmed_retention": float(retained / confirmed.sum()),
                "false_positive_recall": float(caught / (~confirmed).sum()),
            }
            print(f"Low SNR {combination} fold {number}: retained {retained}, flagged {caught}", flush=True)
            yield row


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Compare feature groups and evaluate a low-SNR screening policy.")
    parser.add_argument("--split", type=Path, default=Path("data/splits/cv_folds.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    split = json.loads(args.split.read_text(encoding="utf-8"))
    audit = json.loads((args.results_dir / "audit_summary.json").read_text(encoding="utf-8"))
    selection = json.loads((args.results_dir / "experiment_a_selection.json").read_text(encoding="utf-8"))
    if any(item["source_sha256"] != split["source_sha256"] for item in (audit, selection)):
        raise ValueError("The audit, experiment A, and split must refer to the same snapshot.")
    _, rows, cv = load_training_data(args.raw_dir / split["source_file"], split)
    y = np.asarray([LABELS[row[LABEL_COLUMN]] for row in rows])
    measurements = {name: numeric_values(rows, name) for group in FEATURE_GROUPS.values() for name in group}
    name = selection["selected_model"]
    parameters = selection["best_parameters_by_model"]
    log_columns = LOG1P_CANDIDATES
    with parallel_config(backend="threading"), threadpool_limits(limits=1):
        models = tuple(dict.fromkeys((name, "Logistic Regression")))
        comparison = list(compare_groups(models, measurements, log_columns, parameters, y, cv, args.jobs))
        write_rows(args.results_dir / "experiment_b_features.csv", comparison)
        screening = list(evaluate_screening(name, measurements, log_columns, parameters, rows, y, cv, args.jobs))
        write_rows(args.results_dir / "low_snr_screening.csv", screening)


if __name__ == "__main__":
    main()
