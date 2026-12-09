"""Find TESS TOIs that point at Kepler KOI host stars and score the transfer without them.

The transfer model learns from Kepler training stars. A TOI on one of those stars, often a Kepler planet
re-observed by TESS (`KP`), is not an independent test case. This script cross-matches the two frozen
snapshots by sky position and reports the TESS metrics on labelled TOIs with no Kepler counterpart.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from config import LABEL_COLUMN
from download_toi import TOI_LABELS, load_toi
from evaluate_screening import ACTIONS, csv_rows, policy_metrics, read_json, write_json
from habitable_zone import write_rows


MATCH_RADIUS_ARCSEC = 5.0
PERIOD_TOLERANCE = 0.01   # relative difference for "same planet" on a matched star


def unit_vectors(ra_deg, dec_deg):
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def cross_match(koi, toi, radius_arcsec=MATCH_RADIUS_ARCSEC):
    """Nearest KOI host within the radius for every TOI, plus whether a KOI on that star has the same period."""
    koi_pos = np.array([[as_float(row["ra"]), as_float(row["dec"])] for row in koi])
    toi_pos = np.array([[as_float(row["ra"]), as_float(row["dec"])] for row in toi])
    usable = np.isfinite(koi_pos).all(1)
    koi_vec = unit_vectors(*koi_pos[usable].T)
    koi_rows = [row for row, ok in zip(koi, usable) if ok]
    limit = np.cos(np.radians(radius_arcsec / 3600))
    matches = []
    for row, position in zip(toi, toi_pos):
        if not np.isfinite(position).all():
            continue
        cosines = koi_vec @ unit_vectors(*position.reshape(2, 1)).ravel()
        nearest = int(np.argmax(cosines))
        if cosines[nearest] < limit:
            continue
        host = koi_rows[nearest]
        same_star = [k for k in koi_rows if k["kepid"] == host["kepid"]]
        period = as_float(row["pl_orbper"])
        planet = next((k for k in same_star if np.isfinite(period) and as_float(k["koi_period"]) > 0
                       and abs(as_float(k["koi_period"]) / period - 1) <= PERIOD_TOLERANCE), None)
        separation = float(np.degrees(np.arccos(min(1.0, cosines[nearest]))) * 3600)
        matches.append({
            "toi": row["toi"], "tfopwg_disp": row["tfopwg_disp"], "kepid": host["kepid"],
            "separation_arcsec": round(separation, 3),
            "same_planet_kepoi_name": planet["kepoi_name"] if planet else "",
            "same_planet_koi_disposition": planet[LABEL_COLUMN] if planet else "",
        })
    return matches


def overlap_summary(matches):
    labelled = [m for m in matches if m["tfopwg_disp"] in TOI_LABELS]
    return {
        "match_radius_arcsec": MATCH_RADIUS_ARCSEC,
        "period_tolerance": PERIOD_TOLERANCE,
        "tois_on_kepler_stars": len(matches),
        "labelled_tois_on_kepler_stars": len(labelled),
        "labelled_same_planet": sum(bool(m["same_planet_kepoi_name"]) for m in labelled),
        "by_tess_and_kepler_label": {
            f"{tess} / {kepler or 'khác hành tinh'}": count for (tess, kepler), count in sorted(Counter(
                (m["tfopwg_disp"], m["same_planet_koi_disposition"]) for m in matches).items())
        },
    }


def independent_metrics(toi, predictions, overlap_ids):
    """TESS transfer metrics on labelled TOIs, split by whether the TOI sits on a Kepler KOI star."""
    by_id = {row["object_id"]: row for row in predictions}
    report = {}
    for name, keep in (("tess_labelled_independent", lambda toi_id: toi_id not in overlap_ids),
                       ("tess_labelled_on_kepler_stars", lambda toi_id: toi_id in overlap_ids)):
        rows = [row for row in toi if row["tfopwg_disp"] in TOI_LABELS and keep(row["toi"])]
        labels = np.asarray([TOI_LABELS[row["tfopwg_disp"]] for row in rows])
        scores = np.asarray([float(by_id[row["toi"]]["screening_score"]) for row in rows])
        actions = np.asarray([by_id[row["toi"]]["screening_action"] for row in rows])
        if not set(actions) <= set(ACTIONS):
            raise ValueError("Unexpected screening action in the saved TESS predictions.")
        report[name] = policy_metrics(labels, scores, actions) if np.unique(labels).size == 2 else {
            "signals": len(rows), "labels": dict(Counter(labels.tolist()))}
    return report


def run(raw_dir, results_dir, split_path):
    split = read_json(split_path)
    koi = csv_rows(raw_dir / split["source_file"])
    _, toi = load_toi(raw_dir)
    matches = cross_match(koi, toi)
    write_rows(results_dir / "tess_kepler_overlap.csv", matches,
               ("toi", "tfopwg_disp", "kepid", "separation_arcsec", "same_planet_kepoi_name", "same_planet_koi_disposition"))
    predictions = csv_rows(results_dir / "tess_screening_predictions.csv")
    report_path = results_dir / "kepler_tess_transfer.json"
    report = read_json(report_path)
    report["tess_kepler_overlap"] = overlap_summary(matches)
    report.update(independent_metrics(toi, predictions, {m["toi"] for m in matches}))
    write_json(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description="Cross-match TESS TOIs with Kepler KOI stars and rescore the transfer.")
    parser.add_argument("--split", type=Path, default=Path("data/splits/cv_folds.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    report = run(args.raw_dir, args.results_dir, args.split)
    print(json.dumps({key: report[key] for key in
                      ("tess_kepler_overlap", "tess_labelled_independent", "tess_labelled_on_kepler_stars")},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
