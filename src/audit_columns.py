import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    COUNT_COLUMNS,
    FEATURE_GROUPS,
    IDENTIFIER_COLUMNS,
    LABEL_COLUMN,
    LABELS,
    LOG1P_CANDIDATES,
    MAX_MISSING_FRACTION,
    PROCESS_METADATA,
    SEED,
    VETTING_COLUMNS,
)


def load_training_data(source, split):
    with source.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != split["source_sha256"]:
            raise ValueError("The source CSV does not match the split manifest.")
    wanted = set(split["train_indices"])
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = {index: row for index, row in enumerate(reader) if index in wanted}
        columns = reader.fieldnames
    if rows.keys() != wanted:
        raise ValueError("Some training records are missing from the source CSV.")
    positions = {index: position for position, index in enumerate(rows)}
    cv = [
        tuple([positions[index] for index in fold[key]] for key in ("train_indices", "validation_indices"))
        for fold in split["cv_folds"]
    ]
    return columns, list(rows.values()), cv


def numeric_values(rows, name):
    values = np.asarray([float(row[name]) if row[name].strip() else np.nan for row in rows])
    values[~np.isfinite(values)] = np.nan
    return values


def screen_column(name, group, values, y):
    missing = np.isnan(values)
    observed = values[~missing]
    record = {
        "column": name,
        "group": group,
        "missing_pct": round(100 * missing.mean(), 3),
        "missing_confirmed_pct": round(100 * missing[y == 0].mean(), 3),
        "missing_false_positive_pct": round(100 * missing[y == 1].mean(), 3),
        "decision": "keep",
        "reason": "candidate measurement available for this feature group",
    }
    if np.unique(y[~missing]).size == 2:
        raw_auc = roc_auc_score(y[~missing], observed)
        auc = max(raw_auc, 1 - raw_auc)
        record["observed_roc_auc_either_direction"] = round(auc, 4)
        if auc >= 0.95:
            record.update(decision="review", reason="single-column AUC at least 0.95")
    if missing.mean() > MAX_MISSING_FRACTION:
        record.update(decision="drop", reason="over 30% missing in the development training set")
    if name in LOG1P_CANDIDATES and observed.size:
        centered = observed - observed.mean()
        std = observed.std()
        skew = float(np.mean((centered / std) ** 3)) if std else 0.0
        record["skew"] = round(skew, 4)
        record["negative_count"] = int(np.count_nonzero(observed < 0))
        record["log1p_candidate"] = bool(skew > 1 and observed.min() >= 0)
    return record


def audit_columns(columns, rows, measurements, y):
    groups = {name: group for group, names in FEATURE_GROUPS.items() for name in names}
    excluded = {
        **dict.fromkeys(VETTING_COLUMNS, ("vetting", "label or disposition information")),
        **dict.fromkeys(IDENTIFIER_COLUMNS, ("identifier", "identifier used only for grouping or traceability")),
        **dict.fromkeys(PROCESS_METADATA, ("metadata", "processing metadata may encode vetting workflow")),
        **dict.fromkeys(COUNT_COLUMNS, ("count", "counts or indices linked to the pipeline workflow")),
    }
    for name in columns:
        if name in measurements:
            yield screen_column(name, groups[name], measurements[name], y)
        else:
            group, reason = excluded.get(name, ("other", "outside the planned feature groups"))
            yield {
                "column": name,
                "group": group,
                "missing_pct": round(100 * sum(not row[name].strip() for row in rows) / len(rows), 3),
                "decision": "drop",
                "reason": reason,
            }


def compare_audit_models(rows, measurements, y, cv):
    basic = np.column_stack([measurements[name] for name in FEATURE_GROUPS["G1"] + FEATURE_GROUPS["G2"]])
    flags = np.isnan(np.column_stack(list(measurements.values()))).astype(int)
    metadata = [{name: row[name].strip() or "<missing>" for name in PROCESS_METADATA} for row in rows]
    models = {
        "dummy_prior": (DummyClassifier(strategy="prior"), basic),
        "metadata_only_random_forest": (
            make_pipeline(DictVectorizer(), RandomForestClassifier(
                n_estimators=150, min_samples_leaf=3, random_state=SEED, n_jobs=2
            )),
            metadata,
        ),
        "missingness_only_logistic": (LogisticRegression(max_iter=1000), flags),
    }
    for add_indicator in (False, True):
        model = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=add_indicator),
            StandardScaler(),
            LogisticRegression(max_iter=1000),
        )
        name = "g1_g2_with_indicators" if add_indicator else "g1_g2_without_indicators"
        models[name] = model, basic

    metrics = ("f1", "average_precision", "roc_auc")
    results = {}
    for name, (model, features) in models.items():
        scores = cross_validate(model, features, y, cv=cv, scoring=metrics, error_score="raise")
        results[name] = {
            metric: {
                "mean": round(float(scores[f"test_{metric}"].mean()), 4),
                "std": round(float(scores[f"test_{metric}"].std()), 4),
            }
            for metric in metrics
        }
    return results


def main():
    parser = argparse.ArgumentParser(description="Audit Kepler KOI columns on the saved training split.")
    parser.add_argument("--split", type=Path, default=Path("data/splits/cv_folds.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    split = json.loads(args.split.read_text(encoding="utf-8"))
    columns, rows, cv = load_training_data(args.raw_dir / split["source_file"], split)
    names = [name for group in FEATURE_GROUPS.values() for name in group]
    absent = (set(names) | set(PROCESS_METADATA) | {LABEL_COLUMN}) - set(columns)
    if absent:
        parser.error(f"Missing columns: {', '.join(sorted(absent))}")
    y = np.asarray([LABELS[row[LABEL_COLUMN]] for row in rows])
    measurements = {name: numeric_values(rows, name) for name in names}
    audit = list(audit_columns(columns, rows, measurements, y))
    results = {
        "training_signals": len(rows),
        "source_sha256": split["source_sha256"],
        "cv_metrics": compare_audit_models(rows, measurements, y, cv),
        "log1p_candidates": [row["column"] for row in audit if row.get("log1p_candidate")],
        "missingness_exclusions": [
            row["column"] for row in audit if row["column"] in measurements and row["decision"] == "drop"
        ],
        "manual_review": [row["column"] for row in audit if row["decision"] == "review"],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in audit for key in row))
    with (args.output_dir / "column_audit.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(audit)
    (args.output_dir / "audit_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
