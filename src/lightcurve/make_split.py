"""Assign stars to synchronized KOI and TCE partitions, ignoring legacy NPZ splits."""

import argparse
from pathlib import Path

import numpy as np
from common import KOI_SPLIT, PARTS, SEED, SPLIT, koi_data, koi_split_sha, save, sha
from features import load_data


def partition(kepid, y, koi_split):
    split, rows = koi_data(koi_split)
    train, test = ({int(rows[i]["kepid"]) for i in split[name + "_indices"]} for name in ("train", "test"))
    if train & test:
        raise ValueError("KOI holdout overlaps training stars")
    stars = set(map(int, kepid))
    groups = {"train": [], "validation": [], "test": sorted(stars & test)}
    rng = np.random.RandomState(SEED)
    for pool, fraction in [(stars & train, 0.9), (stars - train - test, 0.8)]:
        order = rng.permutation(sorted(pool)).tolist()
        a = int(fraction * len(order))
        b = len(order) if fraction == 0.9 else int(0.9 * len(order))
        groups["train"].extend(order[:a])
        groups["validation"].extend(order[a:b])
        groups["test"].extend(order[b:])
    assigned = [k for group in groups.values() for k in group]
    if len(assigned) != len(stars) or set(assigned) != stars or set(groups["test"]) & train:
        raise ValueError("Invalid grouped split")
    counts = {}
    for name in PARTS:
        labels = y[np.isin(kepid, groups[name])]
        if set(labels) != {0, 1}:
            raise ValueError(f"{name} needs both labels")
        counts[name] = dict(
            tce=len(labels), stars=len(groups[name]), pc=int(labels.sum()), pc_fraction=float(labels.mean())
        )
    return dict(
        seed=SEED,
        koi_source_sha256=split["source_sha256"],
        koi_split_sha256=koi_split_sha(koi_split),
        counts=counts,
        stars=groups,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--npz", type=Path)
    inputs.add_argument("--catalog", type=Path, help="Preview only, before preprocessing exclusions")
    p.add_argument("--koi-split", type=Path, default=KOI_SPLIT)
    p.add_argument("--split", type=Path, default=SPLIT)
    args = p.parse_args(argv)
    if args.catalog:
        from preprocess import load_catalog

        catalog = load_catalog(args.catalog)
        stars = catalog.kepid.to_numpy()
        y = (catalog.av_training_set == "PC").to_numpy(dtype=int)
    else:
        data = load_data(args.npz)
        stars, y = data["kepid"], data["y"]
    split = partition(stars, y, args.koi_split)
    split["npz_sha256"] = sha(args.npz) if args.npz else None
    if args.catalog:
        split["catalog_sha256"] = sha(args.catalog)
    digest = args.split.with_suffix(".sha256")
    if digest.exists():
        raise FileExistsError(digest)
    save(args.split, split)
    with digest.open("x", encoding="ascii", newline="\n") as f:
        f.write(f"{sha(args.split)}  {args.split.name}\n")
    print(split["counts"], sha(args.split))


if __name__ == "__main__":
    main()
