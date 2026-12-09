import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FEATURES = (
    "koi_period",
    "koi_duration",
    "koi_depth",
    "koi_model_snr",
    "koi_steff",
    "koi_slogg",
    "koi_srad",
)
LABELS = {"CONFIRMED": 0, "FALSE POSITIVE": 1}
LABEL_COLUMN = "koi_disposition"
GROUP_COLUMN = "kepid"


def load_koi(path):
    features, labels, groups = [], [], []
    dispositions = Counter()
    with path.open(encoding="utf-8-sig", newline="") as source:
        # NASA's interactive export can include metadata lines before the CSV header.
        rows = csv.DictReader(line for line in source if not line.startswith("#"))
        missing = set((*FEATURES, LABEL_COLUMN, GROUP_COLUMN)) - set(rows.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
        for row in rows:
            disposition = row[LABEL_COLUMN].strip().upper()
            dispositions[disposition] += 1
            if disposition not in LABELS:
                continue
            if not row[GROUP_COLUMN].strip():
                raise ValueError(f"Missing kepid on line {rows.line_num}")
            groups.append(int(row[GROUP_COLUMN]))
            labels.append(LABELS[disposition])
            features.append([float(row[name]) if row[name].strip() else np.nan for name in FEATURES])
    values = np.asarray(features, dtype=float).reshape(-1, len(FEATURES))
    values[~np.isfinite(values)] = np.nan
    return values, np.asarray(labels), np.asarray(groups), dispositions


def evaluate(name, model, x, y, train, test):
    model.fit(x[train], y[train])
    predictions = model.predict(x[test])
    scores = model.predict_proba(x[test])[:, 1]
    precision, recall, f1, _ = precision_recall_fscore_support(
        y[test], predictions, average="binary", zero_division=0
    )
    print(f"\n{name} (positive class: FALSE POSITIVE)")
    print(f"Precision={precision:.3f}  Recall={recall:.3f}  F1={f1:.3f}")
    print(f"ROC-AUC={roc_auc_score(y[test], scores):.3f}")
    print(f"Average precision={average_precision_score(y[test], scores):.3f}")
    print("Confusion matrix (actual rows, predicted columns, order: CONFIRMED, FALSE POSITIVE)")
    print(confusion_matrix(y[test], predictions, labels=[0, 1]))


def main():
    parser = argparse.ArgumentParser(description="Evaluate baseline classifiers on Kepler KOI data.")
    parser.add_argument("csv", nargs="?", type=Path, default=Path(__file__).with_name("kepler_koi.csv"))
    args = parser.parse_args()
    x, y, groups, dispositions = load_koi(args.csv)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train, test = next(splitter.split(x, y, groups=groups))
    if any(np.unique(y[split]).size != 2 for split in (train, test)):
        raise ValueError("Train and test must each contain both classes.")

    print(f"Catalog labels: {dict(sorted(dispositions.items()))}")
    for split_name, split in (("Train", train), ("Test", test)):
        confirmed, false_positive = np.bincount(y[split], minlength=2)
        print(
            f"{split_name}: {len(split)} signals from {len(np.unique(groups[split]))} stars "
            f"({confirmed} confirmed, {false_positive} false positives)"
        )

    models = {
        "Dummy Classifier": DummyClassifier(strategy="prior"),
        "Logistic Regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000),
        ),
    }
    for name, model in models.items():
        evaluate(name, model, x, y, train, test)


if __name__ == "__main__":
    main()
