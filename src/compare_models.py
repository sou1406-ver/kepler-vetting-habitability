import argparse
import csv
import json
from pathlib import Path

import numpy as np
from joblib import parallel_config
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import GridSearchCV
from threadpoolctl import threadpool_limits

from audit_columns import load_training_data, numeric_values
from config import FEATURE_GROUPS, LABEL_COLUMN, LABELS, LOG1P_CANDIDATES
from pipeline import build_pipeline, model_specs


SCORING = {
    "f1": "f1",
    "ap": "average_precision",
    "roc_auc": "roc_auc",
    "recall_confirmed": make_scorer(recall_score, pos_label=LABELS["CONFIRMED"]),
}


def compare_models(x, y, cv, features, log_columns, jobs):
    configurations, best = [], []
    with parallel_config(backend="threading"), threadpool_limits(limits=1):
        for name, (estimator, grid) in model_specs().items():
            search = GridSearchCV(
                build_pipeline(name, estimator, features, log_columns),
                {f"model__{key}": values for key, values in grid.items()},
                cv=cv, scoring=SCORING, refit="f1", n_jobs=jobs, error_score="raise",
            )
            print(f"Evaluating {name} ...", flush=True)
            search.fit(x, y)
            output = search.cv_results_
            rows = []
            for index, parameters in enumerate(output["params"]):
                row = {"model": name, "parameters": {key.removeprefix("model__"): value for key, value in parameters.items()}}
                for metric in SCORING:
                    row[f"{metric}_mean"] = float(output[f"mean_test_{metric}"][index])
                    row[f"{metric}_std"] = float(output[f"std_test_{metric}"][index])
                    for fold in range(len(cv)):
                        row[f"{metric}_fold_{fold + 1}"] = float(output[f"split{fold}_test_{metric}"][index])
                row["fit_seconds_mean"] = float(output["mean_fit_time"][index])
                rows.append(row)
            configurations.extend(rows)
            winner = rows[search.best_index_]
            best.append(winner)
            print(f"{name}: F1={winner['f1_mean']:.4f}, AP={winner['ap_mean']:.4f}", flush=True)
    return configurations, best


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "parameters": json.dumps(row["parameters"], sort_keys=True)})


def main():
    parser = argparse.ArgumentParser(description="Experiment A: compare Kepler KOI models using training CV only.")
    parser.add_argument("--split", type=Path, default=Path("data/splits/cv_folds.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    split = json.loads(args.split.read_text(encoding="utf-8"))
    audit = json.loads((args.results_dir / "audit_summary.json").read_text(encoding="utf-8"))
    if audit["source_sha256"] != split["source_sha256"]:
        raise ValueError("The audit and split refer to different source files.")
    if audit["manual_review"]:
        raise ValueError("Resolve audit columns flagged for review before comparing models.")
    _, rows, cv = load_training_data(args.raw_dir / split["source_file"], split)
    features = tuple(name for group in FEATURE_GROUPS.values() for name in group)
    x = np.column_stack([numeric_values(rows, name) for name in features])
    y = np.asarray([LABELS[row[LABEL_COLUMN]] for row in rows])
    configurations, best = compare_models(x, y, cv, features, LOG1P_CANDIDATES, args.jobs)

    ranked = sorted(best, key=lambda row: row["f1_mean"], reverse=True)
    leader = ranked[0]
    contenders = [row for row in best if leader["f1_mean"] - row["f1_mean"] <= leader["f1_std"]]
    selected = max(contenders, key=lambda row: row["ap_mean"])
    write_csv(args.results_dir / "experiment_a_grid.csv", configurations)
    write_csv(args.results_dir / "experiment_a_models.csv", ranked)
    selection = {
        "source_sha256": split["source_sha256"],
        "rule": "Among models within one F1 standard deviation of the F1 leader, select by mean AP.",
        "f1_leader": leader["model"],
        "contenders": [row["model"] for row in contenders],
        "selected_model": selected["model"],
        "selected_parameters": selected["parameters"],
        "best_parameters_by_model": {row["model"]: row["parameters"] for row in best},
    }
    (args.results_dir / "experiment_a_selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(f"Selected for Experiment B: {selected['model']}")


if __name__ == "__main__":
    main()
