import argparse
import csv
import hashlib
import json
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
from joblib import parallel_config
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from audit_columns import load_training_data, numeric_values
from config import COMMON_FEATURES, FEATURE_GROUPS, GROUP_COLUMN, LABEL_COLUMN, LABELS, LOG1P_CANDIDATES, SEED
from download_toi import TOI_CANDIDATES, TOI_LABELS, load_toi
from habitable_zone import write_rows
from pipeline import build_pipeline, model_specs
from run_kepler_stages import RETENTION_TARGET, evaluate_policy, queue, score_limits


VETTING_FLAGS = ("koi_fpflag_nt", "koi_fpflag_ss", "koi_fpflag_co", "koi_fpflag_ec")
FOLLOW_UP = "prioritize_follow_up"
MANUAL = "manual_review"
FLAG = "flag_likely_false_positive"
ACTIONS = (FOLLOW_UP, MANUAL, FLAG)
BOOTSTRAPS = 2000


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload, mode="w"):
    with path.open(mode, encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")


def matrix(rows, columns):
    return np.column_stack([numeric_values(rows, column) for column in columns])


def environment():
    return {"python": platform.python_version(), **{
        name: version(name) for name in (
            "numpy", "scipy", "scikit-learn", "xgboost", "joblib", "threadpoolctl", "narwhals", "cloudpickle"
        )
    }}


def model_from(policy, features):
    estimator = model_specs()["XGBoost"][0].set_params(**policy["parameters"])
    return build_pipeline("XGBoost", estimator, features, tuple(policy["log1p_columns"]))


def freeze(args, split, train, y, split_sha):
    selection = read_json(args.results_dir / "experiment_a_selection.json")
    summary = read_json(args.results_dir / "kepler_two_stage_summary.json")
    if any(report["source_sha256"] != split["source_sha256"] for report in (selection, summary)):
        raise ValueError("The development artifacts must use the frozen KOI snapshot.")
    development = {row["kepoi_name"]: row for row in csv_rows(args.results_dir / "kepler_two_stage_catalog.csv")}
    oof = [development[row["kepoi_name"]] for row in train]
    if any(row["screening_evidence"] != "training_out_of_fold" for row in oof):
        raise ValueError("Thresholds require out-of-fold scores on the development train only.")
    lower, upper = score_limits(y, np.asarray([float(row["screening_score"]) for row in oof]))
    limits = {"follow_up_below": lower, "flag_above": upper}
    if limits != summary["candidate_thresholds"]:
        raise ValueError("The development predictions and policy summary disagree.")
    snr = numeric_values(train, "koi_model_snr")
    policy = {
        "model": "XGBoost",
        "features": [name for group in FEATURE_GROUPS.values() for name in group],
        "log1p_columns": list(LOG1P_CANDIDATES),
        "parameters": {
            **selection["best_parameters_by_model"]["XGBoost"],
            "subsample": 0.8, "colsample_bytree": 0.8, "tree_method": "hist", "random_state": SEED, "n_jobs": 1,
        },
        "thresholds": limits,
        "binary_threshold": 0.5,
        "threshold_source": "Kepler training out-of-fold predictions across the five saved folds",
        "retention_target": RETENTION_TARGET,
        "low_snr_cutoff": float(np.quantile(snr[np.isfinite(snr)], 0.25)),
        "source_sha256": split["source_sha256"],
        "split_sha256": split_sha,
        "environment": environment(),
    }
    write_json(args.results_dir / "frozen_policy.json", policy, mode="x")
    print(json.dumps(policy, indent=2))


def binary_metrics(y, scores, cutoff, weights=None):
    predicted = scores > cutoff
    return {
        "f1": f1_score(y, predicted, sample_weight=weights, zero_division=0),
        "ap": average_precision_score(y, scores, sample_weight=weights),
    }


def policy_metrics(y, scores, actions, cutoff=0.5):
    confirmed, flagged = y == 0, actions == FLAG
    return {
        **binary_metrics(y, scores, cutoff),
        "binary_confusion_matrix_labels": [0, 1],
        "binary_confusion_matrix": confusion_matrix(y, scores > cutoff, labels=[0, 1]).tolist(),
        "actions_by_class": {
            name: {action: int(np.count_nonzero((y == label) & (actions == action))) for action in ACTIONS}
            for name, label in LABELS.items()
        },
        "confirmed_flagged": int(np.count_nonzero(confirmed & flagged)),
        "confirmed_total": int(confirmed.sum()),
        "manual_review_rate": float((actions == MANUAL).mean()),
        "signals": len(y),
    }


def clustered_intervals(y, scores, actions, stars, cutoff):
    unique_stars, positions = np.unique(stars, return_inverse=True)
    rng = np.random.default_rng(SEED)
    confirmed = y == 0
    flagged = actions == FLAG
    draws = []
    for _ in range(BOOTSTRAPS):
        counts = np.bincount(rng.integers(len(unique_stars), size=len(unique_stars)), minlength=len(unique_stars))
        weights = counts[positions]
        if not weights[confirmed].any() or not weights[~confirmed].any():
            continue
        draws.append({
            **binary_metrics(y, scores, cutoff, weights),
            "manual_review_rate": np.average(actions == MANUAL, weights=weights),
            "confirmed_flagged_rate": np.average(flagged[confirmed], weights=weights[confirmed]),
            "false_positive_flagged_rate": np.average(flagged[~confirmed], weights=weights[~confirmed]),
        })
    return {
        "unit": GROUP_COLUMN, "stars": len(unique_stars), "replicates": len(draws),
        "percentile_95": {
            name: np.quantile([draw[name] for draw in draws], [0.025, 0.975]).tolist() for name in draws[0]
        },
    }


def subgroup_errors(rows, y, actions, snr_cutoff):
    snr = numeric_values(rows, "koi_model_snr")
    groups = {"snr_low": snr <= snr_cutoff, "snr_higher": snr > snr_cutoff, "snr_missing": ~np.isfinite(snr)}
    groups.update({flag: np.asarray([row[flag] == "1" for row in rows]) for flag in VETTING_FLAGS})
    return {name: {
        "signals": int(mask.sum()),
        "confirmed_flagged": int(np.count_nonzero(mask & (y == 0) & (actions == FLAG))),
        "confirmed_total": int(np.count_nonzero(mask & (y == 0))),
        "false_positives_flagged": int(np.count_nonzero(mask & (y == 1) & (actions == FLAG))),
        "false_positives_total": int(np.count_nonzero(mask & (y == 1))),
        "manual_review": int(np.count_nonzero(mask & (actions == MANUAL))),
    } for name, mask in groups.items()}


def evaluate_test(args, split, train, y, policy, policy_sha):
    report_path = args.results_dir / "kepler_test_metrics.json"
    if report_path.exists():
        raise ValueError("This results directory already records a Kepler test evaluation.")
    if policy["environment"] != environment():
        raise ValueError("Use the Python environment recorded in the frozen policy.")
    features = tuple(policy["features"])
    with threadpool_limits(limits=1):
        model = model_from(policy, features).fit(matrix(train, features), y)
        report = {"frozen_policy_sha256": policy_sha, "state": "started"}
        write_json(report_path, report, mode="x")
        catalog = csv_rows(args.raw_dir / split["source_file"])
        test = [catalog[index] for index in split["test_indices"]]
        labels = np.asarray([LABELS[row[LABEL_COLUMN]] for row in test])
        scores = model.predict_proba(matrix(test, features))[:, 1]
    limits = policy["thresholds"]
    actions = queue(scores, (limits["follow_up_below"], limits["flag_above"]))
    report.update(
        state="complete", thresholds=limits,
        **policy_metrics(labels, scores, actions, policy["binary_threshold"]),
        bootstrap=clustered_intervals(labels, scores, actions, [row[GROUP_COLUMN] for row in test], policy["binary_threshold"]),
        low_snr_cutoff=policy["low_snr_cutoff"],
        subgroup_errors=subgroup_errors(test, labels, actions, policy["low_snr_cutoff"]),
    )
    predictions = [{"object_id": row["kepoi_name"], "screening_score": float(score),
                    "screening_action": action, "screening_evidence": "kepler_holdout"}
                   for row, score, action in zip(test, scores, actions)]
    write_rows(args.results_dir / "kepler_test_predictions.csv", predictions, tuple(predictions[0]))
    write_json(report_path, report)
    print(json.dumps(report, indent=2))


def evaluate_transfer(args, train, y, cv, policy):
    manifest, toi = load_toi(args.raw_dir)
    features = tuple(COMMON_FEATURES)
    x = matrix(train, features)
    x_toi = matrix(toi, [column for column, unit in COMMON_FEATURES.values()])
    stars = np.asarray([row[GROUP_COLUMN] for row in train])
    model = model_from(policy, features)
    with parallel_config(backend="threading"), threadpool_limits(limits=1):
        oof, cv_actions, _ = evaluate_policy(model, x, y, stars, cv, args.jobs)
        lower, upper = score_limits(y, oof)
        scores = model.fit(x, y).predict_proba(x_toi)[:, 1]
    actions = queue(scores, (lower, upper))
    dispositions = [row["tfopwg_disp"] for row in toi]
    labelled = np.asarray([label in TOI_LABELS for label in dispositions])
    labels = np.asarray([TOI_LABELS[label] for label in dispositions if label in TOI_LABELS])
    cv_by_fold = [binary_metrics(y[val], oof[val], 0.5) for _, val in cv]
    full = next(row for row in csv_rows(args.results_dir / "experiment_a_models.csv") if row["model"] == "XGBoost")
    report = {
        "source_sha256": manifest["source_sha256"],
        "features": list(features),
        "kepler_cv": policy_metrics(y, oof, cv_actions),
        "kepler_cv_fold_mean": {name: float(np.mean([row[name] for row in cv_by_fold])) for name in cv_by_fold[0]},
        "kepler_full_cv_fold_mean": {name: float(full[f"{name}_mean"]) for name in cv_by_fold[0]},
        "thresholds_from_kepler_only": {"follow_up_below": lower, "flag_above": upper},
        "tess_labelled": policy_metrics(labels, scores[labelled], actions[labelled]),
        "tess_label_mapping": TOI_LABELS,
        "tess_candidates": dict(Counter(action for action, label in zip(actions, dispositions) if label in TOI_CANDIDATES)),
    }
    predictions = []
    for row, score, action, label in zip(toi, scores, actions, dispositions):
        if label in TOI_LABELS:
            evidence = "tess_labelled_transfer"
        elif label in TOI_CANDIDATES:
            evidence = "tess_candidate_transfer"
        else:
            evidence = "tess_unlabelled_transfer"
        predictions.append({"object_id": row["toi"], "screening_score": float(score),
                            "screening_action": action, "screening_evidence": evidence})
    write_rows(args.results_dir / "tess_screening_predictions.csv", predictions, tuple(predictions[0]))
    write_json(args.results_dir / "kepler_tess_transfer.json", report)
    # TOIs on Kepler KOI stars are not independent of the Kepler training set: report metrics without them too.
    from tess_overlap import run as add_overlap
    report = add_overlap(args.raw_dir, args.results_dir, args.split)
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description="Freeze a Kepler policy, evaluate the holdout, or transfer to TESS.")
    parser.add_argument("stage", choices=("freeze", "test", "transfer"))
    parser.add_argument("--split", type=Path, default=Path("data/splits/cv_folds.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    split = read_json(args.split)
    split_sha = hashlib.sha256(args.split.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    _, train, cv = load_training_data(args.raw_dir / split["source_file"], split)
    y = np.asarray([LABELS[row[LABEL_COLUMN]] for row in train])
    if args.stage == "freeze":
        freeze(args, split, train, y, split_sha)
        return
    policy_path = args.results_dir / "frozen_policy.json"
    policy = read_json(policy_path)
    if policy["source_sha256"] != split["source_sha256"] or policy["split_sha256"] != split_sha:
        raise ValueError("The KOI snapshot and split must match the frozen policy.")
    if args.stage == "test":
        policy_sha = hashlib.sha256(policy_path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
        evaluate_test(args, split, train, y, policy, policy_sha)
    else:
        evaluate_transfer(args, train, y, cv, policy)


if __name__ == "__main__":
    main()
