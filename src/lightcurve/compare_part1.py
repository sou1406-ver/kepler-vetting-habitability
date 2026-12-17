"""Compare stored scores on the intersection of the two holdouts, using KOI labels."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np
from common import (
    KOI_SPLIT,
    SEED,
    koi_data,
    koi_split_sha,
    parser,
    read,
    save,
    sha,
    write_csv,
)
from metrics import intervals
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def ranking(y, score):
    return dict(
        ap=float(average_precision_score(y, score)),
        auc=float(roc_auc_score(y, score)),
        f1=float(f1_score(y, score > 0.5, zero_division=0)),
    )


def main(argv=None):
    p = parser(__doc__)
    p.add_argument("--koi-split", type=Path, default=KOI_SPLIT)
    p.add_argument("--koi-predictions", type=Path, default=Path("results/kepler_test_predictions.csv"))
    args = p.parse_args(argv)
    out = args.results_dir
    for name in ("compare_part1.json", "compare_part1.csv"):
        if (out / name).exists():
            raise FileExistsError(out / name)
    hashes = dict(npz_sha256=sha(args.npz), split_sha256=sha(args.split))
    report = read(out / "test_metrics.json")
    predictions = out / "test_predictions.csv"
    if (
        report["state"] != "complete"
        or report["predictions_sha256"] != sha(predictions)
        or any(report[k] != v for k, v in hashes.items())
    ):
        raise ValueError("Incomplete or inconsistent evaluation")
    split = read(args.split)
    if split["koi_split_sha256"] != koi_split_sha(args.koi_split):
        raise ValueError("KOI split mismatch")
    koi, catalog = koi_data(args.koi_split)
    holdout = {catalog[i]["kepoi_name"]: catalog[i] for i in koi["test_indices"]}
    saved = read_rows(args.koi_predictions)
    if len(saved) != len(holdout) or {r["object_id"] for r in saved} != holdout.keys():
        raise ValueError("Unexpected KOI holdout IDs")
    tce = {}
    test_stars = set(split["stars"]["test"])
    for row in read_rows(predictions):
        key = int(row["kepid"]), int(row["tce_plnt_num"])
        if key in tce or key[0] not in test_stars or any(row[k] != v for k, v in hashes.items()):
            raise ValueError(f"Duplicate or invalid prediction {key}")
        tce[key] = row
    rows = []
    matches = Counter()
    for pred in saved:
        obj = holdout[pred["object_id"]]
        num = obj["koi_tce_plnt_num"].strip()
        if not num:
            continue
        key = int(obj["kepid"]), int(num)
        if key not in tce:
            continue
        item = tce[key]
        matches[item["tce_id"]] += 1
        s1 = float(pred["screening_score"])
        s2 = 1 - float(item["p_planet"])
        rows.append(
            dict(
                kepoi_name=obj["kepoi_name"],
                kepid=key[0],
                tce_plnt_num=key[1],
                tce_id=item["tce_id"],
                koi_disposition=obj["koi_disposition"],
                av_training_set=item["av_training_set"],
                y_true={"CONFIRMED": 0, "FALSE POSITIVE": 1}[obj["koi_disposition"]],
                screening_score=s1,
                score_lightcurve_fp=s2,
                disagree=(s1 > 0.5) != (s2 > 0.5),
            )
        )
    for row in rows:
        row["matched_koi_count"] = matches[row["tce_id"]]
    y = np.array([r["y_true"] for r in rows])
    if len(np.unique(y)) != 2:
        raise ValueError("Need both KOI classes in matched holdouts")
    stars = np.array([r["kepid"] for r in rows])
    disagreements = [r for r in rows if r["disagree"]]
    summary = dict(
        **hashes,
        n=len(rows),
        stars=int(np.unique(stars).size),
        positive="FALSE POSITIVE",
        distinct_tce=len(matches),
        shared_tce=sum(n > 1 for n in matches.values()),
        rule="score > 0.5",
        disagreements=len(disagreements),
        examples=disagreements[:5],
        note="Part 2 trained on DR24 PC vs AFP/NTP, not KOI dispositions. TCE numbers can change across releases.",
    )
    for key, col in [("part1", "screening_score"), ("part2", "score_lightcurve_fp")]:
        score = np.array([r[col] for r in rows])
        summary[key] = ranking(y, score)
        summary[key]["bootstrap"] = intervals(y, stars, lambda i, s=score: ranking(y[i], s[i]), seed=SEED)
    write_csv(out / "compare_part1.csv", rows, hashes)
    save(out / "compare_part1.json", summary)
    print("Common KOIs:", len(rows), "Disagreements:", len(disagreements))


if __name__ == "__main__":
    main()
