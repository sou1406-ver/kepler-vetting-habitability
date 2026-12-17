"""Shared paths and provenance. All commands run from the repository root."""

import argparse
import csv
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np

SEED = 123
PARTS = ("train", "validation", "test")
RESULTS = Path("results/lightcurve")
SPLIT = Path("data/splits/lightcurve_split.json")
KOI_SPLIT = Path("data/splits/cv_folds.json")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def koi_split_sha(path):
    # Same newline normalization as evaluate_screening.py on Windows and Linux.
    return hashlib.sha256(path.read_text(encoding="utf8").encode("utf8")).hexdigest()


def save(path, data, mode="x"):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open(mode, encoding="utf8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def write_csv(path, rows, hashes):
    with path.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=[*rows[0], *hashes])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, **hashes})


def versions():
    packages = (
        "numpy",
        "scipy",
        "pandas",
        "scikit-learn",
        "flaml",
        "lazypredict",
        "xgboost",
        "lightgbm",
        "catboost",
        "threadpoolctl",
        "astropy",
        "pydl",
        "requests",
        "urllib3",
    )
    return {"python": platform.python_version(), **{p: version(p) for p in packages}}


def koi_data(split_path):
    split = read(split_path)
    path = split_path.parent.parent / "raw" / split["source_file"]
    if sha(path) != split["source_sha256"]:
        raise ValueError("KOI snapshot SHA-256 mismatch")
    with path.open(encoding="utf-8-sig", newline="") as f:
        return split, list(csv.DictReader(f))


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--npz", type=Path, required=True)
    p.add_argument("--split", type=Path, default=SPLIT)
    p.add_argument("--results-dir", type=Path, default=RESULTS)
    return p


def load_run(args):
    from features import load_data

    split = read(args.split)
    hashes = {"npz_sha256": sha(args.npz), "split_sha256": sha(args.split)}
    if split["npz_sha256"] != hashes["npz_sha256"] or split["seed"] != SEED:
        raise ValueError("Split does not match the NPZ or seed")
    if args.split.with_suffix(".sha256").read_text().split()[0] != hashes["split_sha256"]:
        raise ValueError("Split SHA-256 mismatch")
    data = load_data(args.npz)
    stars = data["kepid"]
    assignment = split["stars"]
    indices = {name: np.flatnonzero(np.isin(stars, assignment[name])) for name in PARTS}
    listed = [k for name in PARTS for k in assignment[name]]
    if len(listed) != len(set(listed)) or set(listed) != set(stars):
        raise ValueError("Star overlap or incomplete split")
    return data, indices, hashes
