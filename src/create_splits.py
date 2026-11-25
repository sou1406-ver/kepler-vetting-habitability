import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.model_selection import StratifiedGroupKFold

from config import GROUP_COLUMN, LABEL_COLUMN, LABELS, N_SPLITS, NASA_KOI_URL, SEED


def load_labels(path):
    indices, labels, groups = [], [], []
    catalog_counts = Counter()
    koi_names = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {LABEL_COLUMN, GROUP_COLUMN, "kepoi_name"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing source columns: {', '.join(sorted(missing))}")
        for index, row in enumerate(reader):
            name = row["kepoi_name"]
            if not name or name in koi_names:
                raise ValueError(f"Missing or duplicate KOI identifier at row {index}: {name!r}")
            koi_names.add(name)
            label = row[LABEL_COLUMN]
            catalog_counts[label] += 1
            if label in LABELS:
                indices.append(index)
                labels.append(LABELS[label])
                groups.append(int(row[GROUP_COLUMN]))
    return np.asarray(indices), np.asarray(labels), np.asarray(groups), catalog_counts


def summarize(labels, groups, positions):
    counts = np.bincount(labels[positions], minlength=2)
    return {
        "signals": len(positions),
        "stars": int(np.unique(groups[positions]).size),
        "labels": {name: int(counts[code]) for name, code in LABELS.items()},
    }


def check_partition(labels, groups, first, second):
    if not set(groups[first]).isdisjoint(groups[second]):
        raise ValueError("The same star appears on both sides of a split.")
    if any(np.unique(labels[part]).size != len(LABELS) for part in (first, second)):
        raise ValueError("Both sides of each split must contain both target classes.")


def make_splits(source):
    indices, labels, groups, catalog_counts = load_labels(source)
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    train, test = next(splitter.split(indices, labels, groups))
    check_partition(labels, groups, train, test)

    folds = []
    for number, (fit, validation) in enumerate(
        splitter.split(indices[train], labels[train], groups[train]), start=1
    ):
        fit, validation = train[fit], train[validation]
        check_partition(labels, groups, fit, validation)
        folds.append({
            "fold": number,
            "train_indices": indices[fit].tolist(),
            "validation_indices": indices[validation].tolist(),
            "train_summary": summarize(labels, groups, fit),
            "validation_summary": summarize(labels, groups, validation),
        })

    with source.open("rb") as original:
        source_hash = hashlib.file_digest(original, "sha256").hexdigest()
    return {
        "source_file": source.name,
        "source_url": NASA_KOI_URL,
        "source_sha256": source_hash,
        "catalog_label_counts": dict(sorted(catalog_counts.items())),
        "scikit_learn_version": sklearn_version,
        "splitter": "StratifiedGroupKFold",
        "seed": SEED,
        "index_basis": "Zero-based raw CSV record position after the header, before label filtering.",
        "train_indices": indices[train].tolist(),
        "test_indices": indices[test].tolist(),
        "train_summary": summarize(labels, groups, train),
        "test_summary": summarize(labels, groups, test),
        "cv_folds": folds,
    }


def main():
    parser = argparse.ArgumentParser(description="Freeze the Kepler KOI test and cross-validation splits.")
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/splits/cv_folds.json"))
    args = parser.parse_args()
    result = make_splits(args.source)
    encoded = json.dumps(result, indent=2) + "\n"
    if args.output.exists():
        if args.output.read_text(encoding="utf-8") != encoded:
            parser.error(f"Existing split differs: {args.output}. Choose a different --output path.")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=args.output.parent, delete=False
        ) as pending:
            pending.write(encoded)
        Path(pending.name).replace(args.output)
    print(f"Catalog: {result['catalog_label_counts']}")
    print(f"Train: {result['train_summary']}")
    print(f"Test: {result['test_summary']}")
    for fold in result["cv_folds"]:
        print(f"Fold {fold['fold']} validation: {fold['validation_summary']}")
    print(f"Split file: {args.output}")


if __name__ == "__main__":
    main()
