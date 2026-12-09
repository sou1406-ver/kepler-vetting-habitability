import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from config import GROUP_COLUMN, LABEL_COLUMN, SEED


# Kopparapu et al. (2014), Table 1, polynomial coefficients for one Earth mass.
BOUNDARIES = {
    "recent_venus": (1.776, 2.136e-4, 2.533e-8, -1.332e-11, -3.097e-15),
    "runaway_greenhouse": (1.107, 1.332e-4, 1.580e-8, -8.308e-12, -1.931e-15),
    "maximum_greenhouse": (0.356, 6.171e-5, 1.698e-9, -3.198e-12, -5.575e-16),
    "early_mars": (0.320, 5.547e-5, 1.526e-9, -2.874e-12, -5.011e-16),
}
TEMPERATURE_RANGE = (2600, 7200)
RADIUS_LIMITS = (1.5, 1.6, 2.0)
MIN_VALID_DRAW_FRACTION = 0.8
MIN_DWARF_LOGG = 4.0
MEASUREMENTS = ("koi_prad", "koi_insol", "koi_steff")


def number(row, field):
    raw = row[field].strip()
    return float(raw) if raw else np.nan


def flux_limit(name, temperature):
    return np.polynomial.polynomial.polyval(temperature - 5780, BOUNDARIES[name])


def in_zone(flux, temperature, *, optimistic=False):
    inner, outer = (
        ("recent_venus", "early_mars") if optimistic else ("runaway_greenhouse", "maximum_greenhouse")
    )
    return (flux >= flux_limit(outer, temperature)) & (flux <= flux_limit(inner, temperature))


def measurement_draws(row, fields, values, rng, n_draws):
    errors = np.asarray([
        (number(row, f"{field}_err1"), -number(row, f"{field}_err2")) for field in fields
    ])
    if not np.isfinite(errors).all() or np.any(errors < 0) or np.any(errors.sum(axis=1) <= 0):
        return None
    perturbation = rng.standard_normal((len(fields), n_draws))
    scales = np.where(perturbation >= 0, errors[:, :1], errors[:, 1:])
    return np.asarray(values)[:, None] + perturbation * scales


def simulate(row, values, rng, n_draws, fallback=None):
    samples = measurement_draws(row, MEASUREMENTS, values, rng, n_draws)
    method = {}
    if samples is None and fallback is not None:
        samples = fallback(row, values, rng, n_draws)
        method = {"uncertainty_method": "tess_proxy_flux"}
    if samples is None:
        return {"uncertainty_status": "incomplete_error_bars"}
    radius, flux, temperature = samples
    valid = (radius > 0) & (flux > 0) & (temperature >= TEMPERATURE_RANGE[0]) & (temperature <= TEMPERATURE_RANGE[1])
    valid_fraction = float(valid.mean())
    if valid_fraction < MIN_VALID_DRAW_FRACTION:
        return {**method, "uncertainty_status": "too_many_out_of_domain_draws", "valid_draw_fraction": valid_fraction}
    radius, flux, temperature = radius[valid], flux[valid], temperature[valid]
    conservative = in_zone(flux, temperature)
    optimistic = in_zone(flux, temperature, optimistic=True)
    return {
        **method,
        "uncertainty_status": "estimated",
        "valid_draw_fraction": valid_fraction,
        "draw_fraction_conservative_hz": float(conservative.mean()),
        "draw_fraction_optimistic_hz": float(optimistic.mean()),
        "draw_fraction_conservative_hz_and_radius_le_1_6": float((conservative & (radius <= 1.6)).mean()),
        "draw_fraction_optimistic_hz_and_radius_le_1_6": float((optimistic & (radius <= 1.6)).mean()),
    }


def evaluate(row, rng, n_draws, fallback=None):
    radius, flux, temperature = (number(row, field) for field in MEASUREMENTS)
    gravity = number(row, "koi_slogg")
    values = (radius, flux, temperature)
    record = {
        "kepoi_name": row["kepoi_name"],
        GROUP_COLUMN: row[GROUP_COLUMN],
        "kepler_name": row["kepler_name"],
        "radius_earth": radius if np.isfinite(radius) else "",
        "insolation_earth": flux if np.isfinite(flux) else "",
        "stellar_teff_k": temperature if np.isfinite(temperature) else "",
        "stellar_logg": gravity if np.isfinite(gravity) else "",
    }
    if not np.isfinite([*values, gravity]).all() or radius <= 0 or flux <= 0:
        return {**record, "assessment": "missing_or_invalid_measurements"}
    if not TEMPERATURE_RANGE[0] <= temperature <= TEMPERATURE_RANGE[1]:
        return {**record, "assessment": "stellar_temperature_out_of_range"}
    if gravity < MIN_DWARF_LOGG:
        return {**record, "assessment": "outside_dwarf_logg_screen"}
    conservative = bool(in_zone(flux, temperature))
    optimistic = bool(in_zone(flux, temperature, optimistic=True))
    record.update(
        assessment="evaluated",
        conservative_outer_flux=float(flux_limit("maximum_greenhouse", temperature)),
        conservative_inner_flux=float(flux_limit("runaway_greenhouse", temperature)),
        nominal_conservative_hz=conservative,
        nominal_optimistic_hz=optimistic,
        **simulate(row, values, rng, n_draws, fallback),
    )
    return record


def write_rows(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_assessment(split, raw_dir, results_dir, draws=4096):
    if draws <= 0:
        raise ValueError("The number of draws must be positive.")
    source = raw_dir / split["source_file"]
    with source.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != split["source_sha256"]:
            raise ValueError("Catalog does not match the screening-stage snapshot.")
    rng = np.random.default_rng(SEED)
    with source.open(encoding="utf-8-sig", newline="") as handle:
        catalog = list(csv.DictReader(handle))
    confirmed = [evaluate(row, rng, draws) for row in catalog if row[LABEL_COLUMN] == "CONFIRMED"]
    evaluated = [row for row in confirmed if row["assessment"] == "evaluated"]
    joint = "draw_fraction_conservative_hz_and_radius_le_1_6"
    shortlist = sorted(
        (row for row in evaluated if (row["nominal_optimistic_hz"] and row["radius_earth"] <= 1.6)
         or row.get(joint, 0) >= 0.5),
        key=lambda row: (-row.get(joint, -1), row["kepoi_name"]),
    )
    summary = {
        "source_file": source.name,
        "source_sha256": split["source_sha256"],
        "catalog_label_counts": dict(Counter(row[LABEL_COLUMN] for row in catalog)),
        "assessment_counts": dict(Counter(row["assessment"] for row in confirmed)),
        "uncertainty_counts": dict(Counter(row["uncertainty_status"] for row in evaluated)),
        "draws_per_planet": draws,
        "radius_sensitivity": [
            {
                "radius_limit_earth": limit,
                "nominal_conservative_hz": sum(row["radius_earth"] <= limit and row["nominal_conservative_hz"] for row in evaluated),
                "nominal_optimistic_hz": sum(row["radius_earth"] <= limit and row["nominal_optimistic_hz"] for row in evaluated),
            }
            for limit in RADIUS_LIMITS
        ],
        "shortlist_size": len(shortlist),
        "joint_draw_fraction_at_least_0_8": sum(row.get(joint, 0) >= 0.8 for row in evaluated),
        "method": {
            "habitable_zone": "Kopparapu et al. (2014), Table 1, one Earth-mass climate-model limits, DOI 10.1088/2041-8205/787/2/L29",
            "minimum_logg_dwarf_proxy": MIN_DWARF_LOGG,
            "temperature_range_kelvin": TEMPERATURE_RANGE,
            "uncertainty": "Independent asymmetric normal perturbations of catalog radius, flux and temperature; fractions conditional on valid draws.",
            "minimum_valid_draw_fraction": MIN_VALID_DRAW_FRACTION,
        },
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in confirmed for key in row))
    write_rows(results_dir / "kepler_habitable_zone.csv", confirmed, fields)
    write_rows(results_dir / "kepler_habitable_zone_shortlist.csv", shortlist, fields)
    (results_dir / "kepler_habitable_zone_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Screen confirmed Kepler KOIs for small size and habitable-zone flux.")
    parser.add_argument("--split", type=Path, default=Path("data/splits/cv_folds.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--draws", type=int, default=4096)
    args = parser.parse_args()
    split = json.loads(args.split.read_text(encoding="utf-8"))
    summary = run_assessment(split, args.raw_dir, args.results_dir, args.draws)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
