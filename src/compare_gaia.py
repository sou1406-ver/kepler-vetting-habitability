import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from joblib import parallel_config
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import cross_val_predict
from threadpoolctl import threadpool_limits

from audit_columns import load_training_data, numeric_values
from config import FEATURE_GROUPS, GROUP_COLUMN, LABEL_COLUMN, LABELS, SEED
from gaia_features import (
    GAIA_ALIGNMENT,
    GAIA_ENVIRONMENT,
    KEPLER_CENTROID,
    environment,
    load_cones,
    signal_features,
)
from pipeline import build_pipeline, model_specs


def join_gaia(rows, cones, depth, centroid_east, centroid_north):
    cache, statuses, joined = {}, [], []
    for index, row in enumerate(rows):
        kepid = int(row[GROUP_COLUMN])
        if kepid not in cache:
            if row["ra"] and row["dec"]:
                sources = list(cones.get(kepid, {}).values())
                cache[kepid] = environment(sources, float(row["ra"]), float(row["dec"]))
            else:
                cache[kepid] = ("missing_coordinates", dict.fromkeys(GAIA_ENVIRONMENT[:-1], np.nan), None)
        status, summary, neighbors = cache[kepid]
        statuses.append(status)
        features = signal_features(neighbors, depth[index], centroid_east[index], centroid_north[index])
        joined.append({**summary, **features})
    return joined, statuses, Counter(status for status, _, _ in cache.values())


def summarize(scores, y, centroid_flag, matched, cv):
    flagged = scores > 0.5
    actual_positive = y == LABELS["FALSE POSITIVE"]
    confirmed = ~actual_positive
    f1_folds = np.asarray([f1_score(y[valid], flagged[valid]) for _, valid in cv])
    return {
        "f1_cv_mean": float(f1_folds.mean()),
        "f1_cv_std": float(f1_folds.std()),
        "average_precision_oof": float(average_precision_score(y, scores)),
        "confirmed_retained": int(np.count_nonzero(confirmed & ~flagged)),
        "confirmed_total": int(confirmed.sum()),
        "centroid_false_positives_flagged": int(np.count_nonzero(centroid_flag & flagged)),
        "centroid_false_positives_total": int(centroid_flag.sum()),
        "f1_matched_oof": float(f1_score(y[matched], flagged[matched])),
    }


def paired_f1_delta(baseline, enhanced, y, stars, replicates=1000):
    _, group = np.unique(stars, return_inverse=True)
    count = int(group.max()) + 1
    positive = y == LABELS["FALSE POSITIVE"]
    true_count = np.bincount(group, weights=positive)

    def counts(scores):
        predicted = scores > 0.5
        hits = np.bincount(group, weights=predicted & positive)
        return hits, np.bincount(group, weights=predicted) + true_count

    base_hit, base_total = counts(baseline)
    gaia_hit, gaia_total = counts(enhanced)
    rng = np.random.default_rng(SEED)
    deltas = []
    for _ in range(replicates):
        sample = rng.integers(0, count, size=count)
        delta = 2 * gaia_hit[sample].sum() / gaia_total[sample].sum()
        delta -= 2 * base_hit[sample].sum() / base_total[sample].sum()
        deltas.append(delta)
    return {
        "oof_f1_delta": float(f1_score(y, enhanced > 0.5) - f1_score(y, baseline > 0.5)),
        "conditional_star_bootstrap_95pct_interval": np.quantile(deltas, [0.025, 0.975]).tolist(),
    }


def write_features(path, rows, joined, statuses):
    fields = ("kepoi_name", GROUP_COLUMN, "match_status", *GAIA_ENVIRONMENT, *GAIA_ALIGNMENT)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row, features, status in zip(rows, joined, statuses):
            measurements = {key: value if np.isfinite(value) else "" for key, value in features.items()}
            writer.writerow({"kepoi_name": row["kepoi_name"], GROUP_COLUMN: row[GROUP_COLUMN],
                             "match_status": status, **measurements})


def main():
    parser = argparse.ArgumentParser(description="Measure the added value of Gaia DR3 neighbors in training CV.")
    parser.add_argument("--gaia", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=Path("data/splits/cv_folds.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    split = json.loads(args.split.read_text(encoding="utf-8"))
    audit = json.loads((args.results_dir / "audit_summary.json").read_text(encoding="utf-8"))
    selection = json.loads((args.results_dir / "experiment_a_selection.json").read_text(encoding="utf-8"))
    if any(result["source_sha256"] != split["source_sha256"] for result in (audit, selection)):
        raise ValueError("Kepler inputs do not refer to the same catalog snapshot.")
    _, rows, cv = load_training_data(args.raw_dir / split["source_file"], split)
    early = FEATURE_GROUPS["G1"] + FEATURE_GROUPS["G2"] + FEATURE_GROUPS["G3"]
    late = early + FEATURE_GROUPS["G4"] + KEPLER_CENTROID
    measurements = {name: numeric_values(rows, name) for name in late}
    cones = load_cones(args.gaia)
    joined, statuses, match_by_star = join_gaia(
        rows, cones, measurements["koi_depth"], *(measurements[name] for name in KEPLER_CENTROID),
    )
    configurations = {
        "kepler_early": early,
        "kepler_early_gaia": early + GAIA_ENVIRONMENT,
        "kepler_with_centroid": late,
        "kepler_with_centroid_gaia": late + GAIA_ENVIRONMENT + GAIA_ALIGNMENT,
    }
    y = np.asarray([LABELS[row[LABEL_COLUMN]] for row in rows])
    stars = np.asarray([int(row[GROUP_COLUMN]) for row in rows])
    matched = np.asarray(statuses) == "matched"
    centroid_flag = (y == LABELS["FALSE POSITIVE"]) & (numeric_values(rows, "koi_fpflag_co") == 1)
    if not matched.any() or not centroid_flag.any():
        raise ValueError("The comparison requires Gaia matches and labeled centroid-offset false positives.")
    for name in GAIA_ENVIRONMENT + GAIA_ALIGNMENT:
        measurements[name] = np.asarray([features[name] for features in joined])
    parameters = selection["best_parameters_by_model"]["XGBoost"]
    results, predictions = {}, {}
    with parallel_config(backend="threading"), threadpool_limits(limits=1):
        for name, features in configurations.items():
            estimator = model_specs()["XGBoost"][0].set_params(**parameters)
            model = build_pipeline("XGBoost", estimator, features, tuple(audit["log1p_candidates"]))
            x = np.column_stack([measurements[feature] for feature in features])
            scores = cross_val_predict(model, x, y, cv=cv, method="predict_proba", n_jobs=args.jobs)[:, 1]
            predictions[name] = scores
            results[name] = summarize(scores, y, centroid_flag, matched, cv)
            print(f"{name}: F1={results[name]['f1_cv_mean']:.4f}", flush=True)
    with args.gaia.open("rb") as handle:
        gaia_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    report = {
        "source_sha256": split["source_sha256"],
        "gaia_file": args.gaia.name,
        "gaia_sha256": gaia_hash,
        "training_signals": len(rows),
        "gaia_match_by_signal": dict(Counter(statuses)),
        "gaia_match_by_star": dict(match_by_star),
        "models": results,
        "paired_comparisons": {
            name: paired_f1_delta(predictions[name], predictions[f"{name}_gaia"], y, stars)
            for name in ("kepler_early", "kepler_with_centroid")
        },
    }
    write_features(args.results_dir / "gaia_training_features.csv", rows, joined, statuses)
    (args.results_dir / "gaia_comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
