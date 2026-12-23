"""Check probability calibration from saved scores. No screening model is refitted.

Part 1 has out-of-fold training scores, so a Platt map is fitted on them and checked once on the test set.
Part 2 stored no validation scores, so only its test calibration is reported. Decisions and published
metrics are unchanged.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from config import LABEL_COLUMN, LABELS, SEED
from evaluate_screening import csv_rows, read_json, write_json

BINS, BOOTSTRAPS, CLIP = 10, 1000, 1e-6


def logit(p):
    p = np.clip(p, CLIP, 1 - CLIP)
    return np.log(p / (1 - p))[:, None]


def platt(y, p):
    return LogisticRegression(C=1e8, max_iter=1000).fit(logit(p), y)


def bins(y, p):
    index = np.minimum((p * BINS).astype(int), BINS - 1)
    return [{"bin": i, "signals": int((index == i).sum()), "mean_score": float(p[index == i].mean()),
             "observed": float(y[index == i].mean())} for i in range(BINS) if (index == i).any()]


def ece(y, p):
    return float(sum(row["signals"] * abs(row["mean_score"] - row["observed"]) for row in bins(y, p)) / len(y))


def summary(y, p, stars):
    unique, group = np.unique(stars, return_inverse=True)
    members = [np.flatnonzero(group == i) for i in range(len(unique))]
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(BOOTSTRAPS):
        i = np.concatenate([members[j] for j in rng.integers(len(unique), size=len(unique))])
        draws.append((ece(y[i], p[i]), brier_score_loss(y[i], p[i])))
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    fit = platt(y, p)
    return {"signals": len(y), "stars": len(unique), "ece": ece(y, p), "ece_ci95": [low[0], high[0]],
            "brier": float(brier_score_loss(y, p)), "brier_ci95": [low[1], high[1]],
            "brier_constant_rate": float(y.mean() * (1 - y.mean())),
            "slope": float(fit.coef_[0, 0]), "intercept": float(fit.intercept_[0]), "bins": bins(y, p)}


def figure(report, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, title, series in (
        (axes[0], "Phần 1 · p(tín hiệu giả)", (("part1_test", "Điểm gốc", "#2664A6", "o"),
                                                ("part1_test_platt", "Sau Platt", "#BC462C", "s"))),
        (axes[1], "Phần 2 · p(PC)", (("part2_test", "Điểm gốc", "#007970", "o"),)),
    ):
        ax.plot([0, 1], [0, 1], "--", color="#162D45", lw=1, label="Hiệu chuẩn hoàn hảo")
        for key, label, color, marker in series:
            rows = report[key]["bins"]
            ax.plot([r["mean_score"] for r in rows], [r["observed"] for r in rows], color=color, lw=1, alpha=.6)
            ax.scatter([r["mean_score"] for r in rows], [r["observed"] for r in rows], color=color, marker=marker,
                       s=[18 + 6 * np.sqrt(r["signals"]) for r in rows], label=f"{label} (ECE {report[key]['ece']:.4f})")
        ax.set(title=title, xlabel="Điểm trung bình trong ô", xlim=(-.03, 1.03), ylim=(-.03, 1.03))
        ax.grid(color="#DFE7EF")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper left", frameon=False, fontsize=9)
    axes[0].set_ylabel("Tỷ lệ lớp dương quan sát được")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=Path("data/splits/cv_folds.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    koi = {r["kepoi_name"]: r for r in csv_rows(args.raw_dir / read_json(args.split)["source_file"])}

    def part1(rows, key):
        source = [koi[r[key]] for r in rows]
        return (np.array([LABELS[r[LABEL_COLUMN]] for r in source]), np.array([float(r["screening_score"]) for r in rows]),
                np.array([r["kepid"] for r in source]))

    y_fit, p_fit, stars_fit = part1([r for r in csv_rows(args.results_dir / "kepler_two_stage_catalog.csv")
                                     if r["screening_evidence"] == "training_out_of_fold"], "kepoi_name")
    y, p, stars = part1(csv_rows(args.results_dir / "kepler_test_predictions.csv"), "object_id")
    if set(stars_fit) & set(stars):
        raise ValueError("Calibration and test stars overlap.")
    model = platt(y_fit, p_fit)
    second = csv_rows(args.results_dir / "lightcurve/test_predictions.csv")
    report = {
        "bins": BINS, "bootstrap_replicates": BOOTSTRAPS, "seed": SEED, "score_clip": CLIP,
        "platt_source": "Part 1 training out-of-fold scores",
        "platt": {"slope": float(model.coef_[0, 0]), "intercept": float(model.intercept_[0])},
        "part1_test": summary(y, p, stars),
        "part1_test_platt": summary(y, model.predict_proba(logit(p))[:, 1], stars),
        "part2_test": summary(np.array([int(r["y_true"]) for r in second]), np.array([float(r["p_planet"]) for r in second]),
                              np.array([r["kepid"] for r in second])),
    }
    write_json(args.results_dir / "calibration.json", report)
    figure(report, args.results_dir / "report/figures/calibration.png")
    for name in ("part1_test", "part1_test_platt", "part2_test"):
        print(name, {k: v for k, v in report[name].items() if k != "bins"})


if __name__ == "__main__":
    main()
