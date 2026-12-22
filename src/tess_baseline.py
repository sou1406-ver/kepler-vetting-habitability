"""Put the Kepler-to-TESS scores next to simple references, using saved predictions only.

No model is refitted. The "all false positive" row is the F1 of a rule that ignores every measurement.
Recalibrated thresholds are chosen on some TESS stars and scored on others, so no TOI sets its own threshold.
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold

from config import N_SPLITS, SEED
from download_toi import TOI_LABELS, load_toi
from evaluate_screening import BOOTSTRAPS, csv_rows, policy_metrics, read_json, write_json
from run_kepler_stages import queue, score_limits


OUTPUT = "tess_baseline.json"


def best_f1_threshold(y, scores):
    """Largest F1 for the rule score > threshold. Ties keep the lowest candidate."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    total = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], total, out=np.zeros_like(total), where=total > 0)
    # precision_recall_curve uses score >= threshold, the repository uses score > threshold.
    return float(np.nextafter(thresholds[int(np.argmax(f1))], -np.inf))


def recalibrate(y, scores, stars):
    predicted = np.zeros(len(y), dtype=bool)
    actions = np.full(len(y), "", dtype="U32")
    folds = []
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for number, (fit, held_out) in enumerate(splitter.split(scores, y, stars), start=1):
        if set(stars[fit]) & set(stars[held_out]):
            raise ValueError("The same TESS star appears on both sides of a calibration fold.")
        cutoff = best_f1_threshold(y[fit], scores[fit])
        limits = score_limits(y[fit], scores[fit])
        predicted[held_out] = scores[held_out] > cutoff
        actions[held_out] = queue(scores[held_out], limits)
        folds.append({"fold": number, "binary_threshold": cutoff,
                      "follow_up_below": limits[0], "flag_above": limits[1]})
    return predicted, actions, folds


def f1_gain_interval(y, first, second, stars):
    """95% interval of F1(first) - F1(second), resampling whole stars."""
    unique, positions = np.unique(stars, return_inverse=True)
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(BOOTSTRAPS):
        weights = np.bincount(rng.integers(len(unique), size=len(unique)), minlength=len(unique))[positions]
        draws.append(f1_score(y, first, sample_weight=weights, zero_division=0)
                     - f1_score(y, second, sample_weight=weights, zero_division=0))
    return np.quantile(draws, [0.025, 0.975]).tolist()


def summarize(y, scores, actions, stars):
    everything = np.ones(len(y), dtype=bool)
    frozen = scores > 0.5
    predicted, new_actions, folds = recalibrate(y, scores, stars)
    kept = {"signals": len(y), "stars": int(np.unique(stars).size), "false_positive_fraction": float(y.mean())}
    def policy(chosen):
        report = policy_metrics(y, scores, chosen)
        return {key: report[key] for key in ("actions_by_class", "manual_review_rate")}
    return {
        **kept,
        "all_false_positive_f1": float(f1_score(y, everything)),
        "random_ranking_ap": float(y.mean()),
        "transfer_ap": float(average_precision_score(y, scores)),
        "kepler_thresholds": {
            "f1": float(f1_score(y, frozen)),
            "f1_gain_over_all_false_positive_ci95": f1_gain_interval(y, frozen, everything, stars),
            **policy(actions),
        },
        "tess_recalibrated_cv": {
            "f1": float(f1_score(y, predicted)),
            "f1_gain_over_kepler_threshold_ci95": f1_gain_interval(y, predicted, frozen, stars),
            "f1_gain_over_all_false_positive_ci95": f1_gain_interval(y, predicted, everything, stars),
            **policy(new_actions),
            "folds": folds,
        },
    }


def run(raw_dir, results_dir):
    manifest, toi = load_toi(raw_dir)
    saved = {row["object_id"]: row for row in csv_rows(results_dir / "tess_screening_predictions.csv")}
    transfer = read_json(results_dir / "kepler_tess_transfer.json")
    if transfer["source_sha256"] != manifest["source_sha256"] or saved.keys() != {row["toi"] for row in toi}:
        raise ValueError("The TESS predictions and the TOI snapshot must match.")
    on_kepler = {row["toi"] for row in csv_rows(results_dir / "tess_kepler_overlap.csv")}
    report = {"source_sha256": manifest["source_sha256"], "positive": "FP or FA", "seed": SEED,
              "bootstrap_unit": "tid", "bootstrap_replicates": BOOTSTRAPS}
    for name, skipped in (("tess_labelled_independent", on_kepler), ("tess_labelled", set())):
        rows = [row for row in toi if row["tfopwg_disp"] in TOI_LABELS and row["toi"] not in skipped]
        y = np.asarray([TOI_LABELS[row["tfopwg_disp"]] for row in rows])
        scores = np.asarray([float(saved[row["toi"]]["screening_score"]) for row in rows])
        actions = np.asarray([saved[row["toi"]]["screening_action"] for row in rows])
        report[name] = summarize(y, scores, actions, np.asarray([row["tid"] for row in rows]))
        if not np.isclose(report[name]["kepler_thresholds"]["f1"], transfer[name]["f1"], rtol=0, atol=1e-12):
            raise ValueError(f"{name} does not reproduce the published transfer F1.")
    return report


def main():
    parser = argparse.ArgumentParser(description="Compare the TESS transfer with simple references.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    report = run(args.raw_dir, args.results_dir)
    write_json(args.results_dir / OUTPUT, report)
    for name in ("tess_labelled_independent", "tess_labelled"):
        row = report[name]
        print(name, "all-FP F1", round(row["all_false_positive_f1"], 4))
        for key in ("kepler_thresholds", "tess_recalibrated_cv"):
            print(" ", key, {k: v for k, v in row[key].items() if k != "folds"})


if __name__ == "__main__":
    main()
