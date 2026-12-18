"""Compare stored scores on the intersection of the two holdouts, using KOI labels."""

import csv
from collections import Counter, defaultdict
from decimal import Decimal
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


PERIOD_LIMIT = Decimal("0.01")


def match_candidates(item, period, candidates):
    """Try the ordinal first, then a unique period match on the same star."""
    number = int(item["tce_plnt_num"])
    direct, compatible = [], []
    rejected = 0
    # Decimal keeps the inclusive 1% boundary exact for catalog values.
    period = Decimal(str(period))
    if not period.is_finite() or period <= 0:
        raise ValueError(f"Invalid TCE period for {item['tce_id']}")
    for obj in candidates:
        ordinal = obj["koi_tce_plnt_num"].strip()
        same = bool(ordinal) and int(ordinal) == number
        koi_period = Decimal(obj["koi_period"].strip() or "NaN")
        if not koi_period.is_finite() or koi_period <= 0:
            continue
        error = abs(koi_period - period) / period
        if error <= PERIOD_LIMIT:
            compatible.append((obj, float(error)))
            if same:
                direct.append((obj, float(error)))
        elif same:
            rejected += 1
    return direct, compatible, rejected


def match_star(items, periods, candidates):
    """Resolve all ordinal matches before considering unambiguous fallbacks."""
    matched, fallback = [], []
    counts = Counter()
    rejected = 0
    for item in items:
        direct, compatible, dropped = match_candidates(item, periods[item["tce_id"]], candidates)
        rejected += dropped
        # Count every compatible TCE, even one already assigned by number.
        counts.update(obj["kepoi_name"] for obj, _ in compatible)
        if direct:
            matched.extend((item, obj, error, "number") for obj, error in direct)
        elif len(compatible) == 1:
            obj, error = compatible[0]
            fallback.append((item, obj, error, "period"))

    numbered = {obj["kepoi_name"] for _, obj, _, _ in matched}
    skipped = 0
    for pair in fallback:
        name = pair[1]["kepoi_name"]
        if name in numbered:
            skipped += 1
        elif counts[name] == 1:
            matched.append(pair)
    return matched, rejected, skipped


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
    by_star = defaultdict(list)
    for obj in holdout.values():
        by_star[int(obj["kepid"])].append(obj)
    scores = {r["object_id"]: float(r["screening_score"]) for r in saved}
    with np.load(args.npz, allow_pickle=False) as data:
        periods = dict(zip(data["tce_id"], data["tce_period"], strict=True))
    seen = set()
    test_stars = set(split["stars"]["test"])
    rows = []
    matches = Counter()
    rejected = skipped = 0
    predictions_by_star = defaultdict(list)
    for row in read_rows(predictions):
        key = int(row["kepid"]), int(row["tce_plnt_num"])
        if key in seen or key[0] not in test_stars or any(row[k] != v for k, v in hashes.items()):
            raise ValueError(f"Duplicate or invalid prediction {key}")
        seen.add(key)
        predictions_by_star[key[0]].append(row)
    for kepid, items in predictions_by_star.items():
        pairs, dropped, duplicates = match_star(items, periods, by_star[kepid])
        rejected += dropped
        skipped += duplicates
        for row, obj, error, method in pairs:
            matches[row["tce_id"]] += 1
            s1 = scores[obj["kepoi_name"]]
            s2 = 1 - float(row["p_planet"])
            rows.append(
                dict(
                    kepoi_name=obj["kepoi_name"],
                    kepid=kepid,
                    tce_plnt_num=int(row["tce_plnt_num"]),
                    tce_id=row["tce_id"],
                    koi_tce_plnt_num=obj["koi_tce_plnt_num"],
                    tce_period=float(periods[row["tce_id"]]),
                    koi_period=obj["koi_period"],
                    relative_period_error=error,
                    match_by=method,
                    koi_disposition=obj["koi_disposition"],
                    av_training_set=row["av_training_set"],
                    y_true={"CONFIRMED": 0, "FALSE POSITIVE": 1}[obj["koi_disposition"]],
                    screening_score=s1,
                    score_lightcurve_fp=s2,
                    disagree=(s1 > 0.5) != (s2 > 0.5),
                )
            )
    if not rows:
        raise ValueError("No KOI matches within 1%")
    distinct_koi = len({row["kepoi_name"] for row in rows})
    if distinct_koi != len(rows):
        raise ValueError("Multiple TCEs matched the same KOI")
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
        distinct_koi=distinct_koi,
        false_positive_fraction=float(y.mean()),
        skipped_already_matched_by_number=skipped,
        distinct_tce=len(matches),
        shared_tce=sum(n > 1 for n in matches.values()),
        matched_by_number=sum(r["match_by"] == "number" for r in rows),
        matched_by_period=sum(r["match_by"] == "period" for r in rows),
        rejected_period_mismatch=rejected,
        period_tolerance=float(PERIOD_LIMIT),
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
