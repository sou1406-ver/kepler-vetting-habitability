import argparse
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from audit_columns import load_training_data
from config import COMMON_FEATURES, GROUP_COLUMN, LABEL_COLUMN, SEED
from download_toi import TOI_LABELS, load_toi
from evaluate_screening import csv_rows, read_json, write_json
from habitable_zone import RADIUS_LIMITS, evaluate, measurement_draws, number, write_rows


CLUSTER_FEATURES = ("radius_earth", "insolation_earth", "stellar_teff_k")
JOINT_FRACTION = "draw_fraction_conservative_hz_and_radius_le_1_6"


def toi_measurements(row):
    normalized = {"kepoi_name": row["toi"], GROUP_COLUMN: row["tid"], "kepler_name": ""}
    for koi, (toi, _) in COMMON_FEATURES.items():
        normalized[koi] = row[toi]
        for suffix in ("err1", "err2"):
            normalized[f"{koi}_{suffix}"] = row.get(f"{toi}{suffix}", "")
    return normalized


def tess_proxy_samples(row, values, rng, n_draws):
    if np.isfinite([number(row, "koi_insol_err1"), number(row, "koi_insol_err2")]).all():
        return None
    radius, flux, teff = values
    fields = ("koi_prad", "koi_steff", "koi_srad", "koi_slogg", "koi_period")
    srad, logg, period = (number(row, field) for field in fields[2:])
    if not np.isfinite([srad, logg, period]).all() or min(srad, period) <= 0:
        return None
    samples = measurement_draws(row, fields, (radius, teff, srad, logg, period), rng, n_draws)
    if samples is None:
        return None
    sampled_radius, sampled_teff, sampled_srad, sampled_logg, sampled_period = samples
    valid = (sampled_srad > 0) & (sampled_period > 0)
    sampled_flux = np.full(n_draws, np.nan)
    # L ∝ R²T⁴, a ∝ (MP²)^(1/3), and M ∝ gR². Anchor the scaling to TOI flux.
    sampled_flux[valid] = flux * (
        (sampled_teff[valid] / teff) ** 4
        * (sampled_srad[valid] / srad) ** (2 / 3)
        * 10 ** (-2 / 3 * (sampled_logg[valid] - logg))
        * (sampled_period[valid] / period) ** (-4 / 3)
    )
    return sampled_radius, sampled_flux, sampled_teff


def assessments(mission, rows, sha, draws):
    rng = np.random.default_rng(SEED)
    is_tess = mission == "TESS"
    result = []
    for row in rows:
        physical = evaluate(toi_measurements(row) if is_tess else row, rng, draws,
                            tess_proxy_samples if is_tess else None)
        object_id = physical.pop("kepoi_name")
        target_id = physical.pop(GROUP_COLUMN)
        physical.pop("kepler_name")
        if "valid_draw_fraction" in physical:
            physical.setdefault("uncertainty_method", "catalog_error_bars")
        shortlisted = (
            physical.get("nominal_optimistic_hz", False) and physical["radius_earth"] <= 1.6
        ) or physical.get(JOINT_FRACTION, 0) >= 0.5
        result.append({
            "mission": mission, "object_id": object_id, "target_id": target_id,
            "catalog_disposition": row["tfopwg_disp" if is_tess else LABEL_COLUMN], "source_sha256": sha,
            "in_atmospheric_shortlist": shortlisted, **physical,
        })
    return result


def physical_summary(rows):
    evaluated = [row for row in rows if row["assessment"] == "evaluated"]
    return {
        "confirmed": len(rows),
        "assessment_counts": dict(Counter(row["assessment"] for row in rows)),
        "uncertainty_counts": dict(Counter(row["uncertainty_status"] for row in evaluated)),
        "estimated_by_method": dict(Counter(row["uncertainty_method"] for row in evaluated
                                            if row["uncertainty_status"] == "estimated")),
        "shortlist": sum(row["in_atmospheric_shortlist"] for row in rows),
        "radius_sensitivity": [{
            "radius_limit_earth": limit,
            "nominal_conservative": sum(row["radius_earth"] <= limit and row["nominal_conservative_hz"] for row in evaluated),
            "nominal_optimistic": sum(row["radius_earth"] <= limit and row["nominal_optimistic_hz"] for row in evaluated),
        } for limit in RADIUS_LIMITS],
    }


def plot_pca(rows, count, variance, path):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True, layout="constrained")
    for mission, axis in zip(("Kepler", "TESS"), axes):
        for cluster in range(count):
            points = [row for row in rows if row["mission"] == mission and row["cluster"] == cluster]
            axis.scatter([row["pc1"] for row in points], [row["pc2"] for row in points],
                         s=10, alpha=0.55, color=f"C{cluster}", label=f"Cụm {cluster}", linewidths=0)
        axis.set_title(f"{mission} (n = {sum(row['mission'] == mission for row in rows):,})")
        axis.set_xlabel(f"PC1 ({variance[0]:.1%})")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel(f"PC2 ({variance[1]:.1%})")
    axes[1].legend(loc="upper right", frameon=False, markerscale=1.4)
    figure.suptitle("Bán kính, bức xạ và nhiệt độ sao của các hành tinh đã xác nhận")
    figure.savefig(path, dpi=165)
    plt.close(figure)


def cluster_confirmed(rows, training_ids, results_dir):
    eligible = [row for row in rows if row["assessment"] == "evaluated"]
    values = np.asarray([[row[name] for name in CLUSTER_FEATURES] for row in eligible])
    train = np.asarray([row["mission"] == "Kepler" and row["object_id"] in training_ids for row in eligible])
    with threadpool_limits(limits=1):
        scaler = StandardScaler().fit(np.log(values[train]))
        standardized = scaler.transform(np.log(values))
        train_x = standardized[train]
        fits = []
        for k in range(2, 6):
            model = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(train_x)
            fits.append((silhouette_score(train_x, model.labels_), model))
        _, model = max(fits, key=lambda fit: fit[0])
        pca = PCA(n_components=2).fit(train_x)
        pcs = pca.transform(standardized)
        labels = model.predict(standardized)
    points = [{
        "mission": row["mission"], "object_id": row["object_id"], "cluster": int(label),
        **dict(zip(CLUSTER_FEATURES, measurement.tolist())), "pc1": float(pc[0]), "pc2": float(pc[1]),
    } for row, label, measurement, pc in zip(eligible, labels, values, pcs)]
    counts = Counter((point["mission"], point["cluster"]) for point in points)
    missions = ("Kepler", "TESS")
    medians = {
        str(label): {mission: {
            feature: float(np.median([row[feature] for row in points if row["mission"] == mission and row["cluster"] == label]))
            for feature in CLUSTER_FEATURES
        } for mission in missions if counts[mission, label]} for label in range(model.n_clusters)
    }
    variance = pca.explained_variance_ratio_.tolist()
    plot_pca(points, model.n_clusters, variance, results_dir / "habitability_pca.png")
    write_rows(results_dir / "habitability_clusters.csv", points, tuple(points[0]))
    return {
        "fit_cohort": "Kepler physically evaluated CONFIRMED objects in development train",
        "fit_objects": int(train.sum()),
        "features": list(CLUSTER_FEATURES),
        "silhouette_by_k": {fit.n_clusters: float(score) for score, fit in fits},
        "selected_k": model.n_clusters,
        "pca_explained_variance_ratio": variance,
        "clusters": [{
            "cluster": label, "counts": {mission: counts[mission, label] for mission in missions},
            "median_physical_values": medians[str(label)],
        } for label in range(model.n_clusters)],
    }


def main():
    parser = argparse.ArgumentParser(description="Compare habitability and clusters in the Kepler and TESS catalogs.")
    parser.add_argument("--split", type=Path, default=Path("data/splits/cv_folds.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--draws", type=int, default=4096)
    args = parser.parse_args()
    if args.draws <= 0:
        parser.error("--draws must be positive")
    split = read_json(args.split)
    source = args.raw_dir / split["source_file"]
    _, train, _ = load_training_data(source, split)
    toi_manifest, toi = load_toi(args.raw_dir)
    koi = [row for row in csv_rows(source) if row[LABEL_COLUMN] == "CONFIRMED"]
    tess = [row for row in toi if TOI_LABELS.get(row["tfopwg_disp"]) == 0]
    koi_results = assessments("Kepler", koi, split["source_sha256"], args.draws)
    tess_results = assessments("TESS", tess, toi_manifest["source_sha256"], args.draws)
    rows = koi_results + tess_results
    results_dir = args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    clustering = cluster_confirmed(rows, {row["kepoi_name"] for row in train}, results_dir)
    fields = list(dict.fromkeys(field for row in rows for field in row))
    write_rows(results_dir / "habitability_assessments.csv", rows, fields)
    shortlisted = [row for row in rows if row["in_atmospheric_shortlist"]]
    shortlisted.sort(key=lambda row: (row["mission"], -row.get(JOINT_FRACTION, -1), row["object_id"]))
    write_rows(results_dir / "atmospheric_targets.csv", shortlisted, fields)
    report = {
        "draws_per_planet": args.draws,
        "kepler_sha256": split["source_sha256"], "tess_sha256": toi_manifest["source_sha256"],
        "Kepler": physical_summary(koi_results), "TESS": physical_summary(tess_results),
        "tess_proxy_flux": "Relative S ∝ Teff^4 Rstar^(2/3) g^(-2/3) P^(-4/3), anchored to nominal TOI flux. "
                           "Independent catalog errors on input parameters, with shared temperature draws.",
        "clustering": clustering,
    }
    write_json(results_dir / "habitability_comparison.json", report)
    print(f"Kepler shortlist: {report['Kepler']['shortlist']}, TESS shortlist: {report['TESS']['shortlist']}; "
          f"selected K: {clustering['selected_k']}")


if __name__ == "__main__":
    main()
