"""Measure the transit inputs against the published model on the published split.

The published test stars were already scored once, so this is a comparison between models, not a new
holdout estimate. Hyperparameters stay frozen, thresholds come from the published validation stars.
"""

import csv
from pathlib import Path

import numpy as np
from common import KOI_SPLIT, PARTS, RESULTS, SEED, koi_data, parser, read, save, sha, versions
from features import evaluation_array, load_data, training_arrays
from learners import restore
from metrics import binary_metrics, intervals, select_f1_threshold
from threadpoolctl import threadpool_limits

FITS = 5
VARIANTS = {
    # name: (transit inputs, train on the stars recovered from the spline error)
    "views_published_stars": (False, False),
    "transit_published_stars": (True, False),
    "views_all_stars": (False, True),
    "transit_all_stars": (True, True),
}


def assignments(data, split, koi_split):
    """Keep every published assignment. Recovered stars never enter validation."""
    stars = data["kepid"]
    parts = {name: np.flatnonzero(np.isin(stars, split["stars"][name])) for name in PARTS}
    known = np.concatenate([np.asarray(split["stars"][name]) for name in PARTS])
    koi, rows = koi_data(koi_split)
    holdout = [int(rows[i]["kepid"]) for i in koi["test_indices"]]
    new = ~np.isin(stars, known)
    on_test = np.isin(stars, split["stars"]["test"]) | np.isin(stars, holdout)
    parts["recovered_train"] = np.flatnonzero(new & ~on_test)
    parts["recovered_test"] = np.flatnonzero(new & on_test)
    return parts


def main(argv=None):
    p = parser(__doc__)
    p.add_argument("--koi-split", type=Path, default=KOI_SPLIT)
    p.add_argument("--published", type=Path, default=RESULTS, help="Directory with the published policy and scores")
    p.add_argument("--n-jobs", type=int, default=4)
    args = p.parse_args(argv)
    output = args.results_dir / "compare_transit.json"
    if output.exists():
        raise FileExistsError(output)
    policy, split, data = read(args.published / "frozen_policy.json"), read(args.split), load_data(args.npz)
    idx = assignments(data, split, args.koi_split)
    with (args.published / "test_predictions.csv").open(encoding="utf8") as f:
        saved = {r["tce_id"]: float(r["p_planet"]) for r in csv.DictReader(f)}
    old = np.array([str(t) in saved for t in data["tce_id"]])
    published = idx["test"][old[idx["test"]]]
    if len(published) != len(saved):
        raise ValueError("The NPZ must contain every published test TCE")
    full = np.sort(np.concatenate([idx["test"], idx["recovered_test"]]))
    y, stars = data["y"], data["kepid"]
    report = dict(
        npz_sha256=sha(args.npz), split_sha256=sha(args.split), policy_sha256=sha(args.published / "frozen_policy.json"),
        note="Published test stars were scored before. Use as a model comparison only.",
        seed=SEED, fits=FITS, versions=versions(), published_test=len(published), full_test=len(full),
        recovered_train=len(idx["recovered_train"]), recovered_test=len(full) - len(published),
        published_scores=binary_metrics(y[published], np.array([saved[t] for t in data["tce_id"][published]]), policy["threshold"]),
        variants={},
    )
    rank = {i: j for j, i in enumerate(full)}
    at = np.array([rank[i] for i in published])
    predicted = {}
    with threadpool_limits(limits=args.n_jobs):
        for name, (transit, recovered) in VARIANTS.items():
            train = np.concatenate([idx["train"], idx["recovered_train"]]) if recovered else idx["train"]
            x, target = training_arrays(data, train, transit)
            xv, xt = (evaluation_array(data, i, transit) for i in (idx["validation"], full))
            runs = []
            for number in range(FITS):
                model = restore(policy).set_params(n_jobs=args.n_jobs)
                if number:  # The first fit keeps the published default seed.
                    model.set_params(random_state=SEED + number)
                model.fit(x, target)
                pc = list(model.classes_).index(1)
                val, score = (model.predict_proba(v)[:, pc] for v in (xv, xt))
                cutoff = select_f1_threshold(y[idx["validation"]], val)
                runs.append(dict(
                    validation=binary_metrics(y[idx["validation"]], val, cutoff),
                    published_test=binary_metrics(y[published], score[at], cutoff),
                    full_test=binary_metrics(y[full], score, cutoff),
                ))
                if number == 0:
                    predicted[name] = score, cutoff
                    if name == "views_published_stars":
                        gap = np.abs(score[at] - [saved[t] for t in data["tce_id"][published]])
                        report["reproduction"] = dict(max_abs_error=float(gap.max()), median_abs_error=float(np.median(gap)))
            report["variants"][name] = dict(transit=transit, train_tce=len(train), runs=runs, mean={
                part: {k: float(np.mean([r[part][k] for r in runs])) for k in ("f1", "average_precision", "roc_auc", "precision", "recall")}
                for part in ("validation", "published_test", "full_test")})
            print(name, report["variants"][name]["mean"], flush=True)

    base, base_cut = predicted["views_published_stars"]
    for name in list(VARIANTS)[1:]:
        score, cut = predicted[name]

        def gain(i, score=score, cut=cut):
            a, b = (binary_metrics(y[published][i], s[at][i], c) for s, c in ((score, cut), (base, base_cut)))
            return {k: a[k] - b[k] for k in ("f1", "average_precision", "roc_auc")}

        report["variants"][name]["gain_over_views_published_stars"] = dict(
            **gain(np.arange(len(published))), bootstrap=intervals(y[published], stars[published], gain, seed=SEED))
    save(output, report)


if __name__ == "__main__":
    main()
