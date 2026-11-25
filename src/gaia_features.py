import csv
from collections import defaultdict
from dataclasses import dataclass
from math import cos, radians

import numpy as np


RADII = (4, 8, 16)
MATCH_RADIUS = 1.5
GAIA_ENVIRONMENT = tuple(
    f"gaia_{quantity}_{radius}as"
    for radius in RADII
    for quantity in ("neighbor_count", "max_neighbor_flux_fraction")
) + ("gaia_nearest_neighbor_as", "gaia_depth_compatible_neighbors_16as")
GAIA_ALIGNMENT = (
    "gaia_centroid_nearest_neighbor_as",
    "gaia_centroid_depth_compatible_neighbor_as",
    "gaia_centroid_neighbor_within_1as",
    "gaia_centroid_depth_compatible_neighbor_within_1as",
)
KEPLER_CENTROID = ("koi_dikco_mra", "koi_dikco_mdec")


@dataclass(frozen=True)
class Source:
    identifier: int
    ra: float
    dec: float
    magnitude: float


def load_cones(path):
    cones = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = {"kepid", "source_id", "ra", "dec", "phot_g_mean_mag"}
        if not fields.issubset(reader.fieldnames or ()):
            raise ValueError("Invalid Gaia cone-search CSV schema.")
        for row in reader:
            source = Source(int(row["source_id"]), float(row["ra"]), float(row["dec"]),
                            float(row["phot_g_mean_mag"]) if row["phot_g_mean_mag"] else np.nan)
            cones[int(row["kepid"])][source.identifier] = source
    if not cones:
        raise ValueError("Gaia cone-search file contains no detections.")
    return cones


def offsets(sources, ra, dec):
    # The local tangent-plane approximation is sufficient at the 20-arcsecond query radius.
    east = np.asarray([((source.ra - ra + 180) % 360 - 180) for source in sources]) * cos(radians(dec)) * 3600
    north = np.asarray([source.dec - dec for source in sources]) * 3600
    return east, north


def match_target(sources, ra, dec):
    east, north = offsets(sources, ra, dec)
    matches = np.flatnonzero(np.hypot(east, north) <= MATCH_RADIUS)
    if len(matches) == 0:
        return "unmatched", None
    if len(matches) != 1:
        return "ambiguous", None
    target = sources[matches[0]]
    return ("matched", target) if np.isfinite(target.magnitude) else ("missing_magnitude", None)


def environment(sources, ra, dec):
    status, target = match_target(sources, ra, dec)
    summary = dict.fromkeys(GAIA_ENVIRONMENT[:-1], np.nan)
    if target is None:
        return status, summary, None
    neighbors = [source for source in sources if source.identifier != target.identifier]
    east, north = offsets(neighbors, target.ra, target.dec)
    distance = np.hypot(east, north)
    flux_ratio = 10 ** (-0.4 * (np.asarray([source.magnitude for source in neighbors]) - target.magnitude))
    for radius in RADII:
        ring = distance <= radius
        measured = flux_ratio[ring & np.isfinite(flux_ratio)]
        summary[f"gaia_neighbor_count_{radius}as"] = int(ring.sum())
        summary[f"gaia_max_neighbor_flux_fraction_{radius}as"] = (
            float(measured.max() / (1 + measured.sum())) if measured.size else (np.nan if ring.any() else 0.0)
        )
    within = distance <= max(RADII)
    if within.any():
        summary["gaia_nearest_neighbor_as"] = float(distance[within].min())
    east, north, flux_ratio = east[within], north[within], flux_ratio[within]
    fractions = flux_ratio / (1 + np.nansum(flux_ratio))
    return status, summary, (east, north, fractions)


def signal_features(neighbors, depth_ppm, centroid_east, centroid_north):
    summary = dict.fromkeys((GAIA_ENVIRONMENT[-1], *GAIA_ALIGNMENT), np.nan)
    if neighbors is None:
        return summary
    east, north, fractions = neighbors
    compatible = None
    if np.isfinite(depth_ppm) and 0 < depth_ppm <= 1e6:
        # A source's fraction of the combined G-band flux bounds the dip it could cause.
        compatible = fractions >= depth_ppm / 1e6
        if not len(fractions) or np.isfinite(fractions).any():
            summary[GAIA_ENVIRONMENT[-1]] = int(compatible.sum())
    if np.isfinite([centroid_east, centroid_north]).all():
        distance = np.hypot(east - centroid_east, north - centroid_north)
        if len(distance):
            summary[GAIA_ALIGNMENT[0]] = float(distance.min())
        if compatible is not None and compatible.any():
            summary[GAIA_ALIGNMENT[1]] = float(distance[compatible].min())
        if np.hypot(centroid_east, centroid_north) <= max(RADII) - 1:
            near = distance <= 1
            summary[GAIA_ALIGNMENT[2]] = int(near.any())
            if compatible is not None and np.isfinite(fractions[near]).all():
                summary[GAIA_ALIGNMENT[3]] = int(np.any(near & compatible))
    return summary
