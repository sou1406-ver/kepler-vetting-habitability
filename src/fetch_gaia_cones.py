import argparse
import csv
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree


TAP_URL = "https://datalab.noirlab.edu/tap/sync"
TABLE = "gaia_dr3.gaia_source"
RADIUS_DEG = 20 / 3600
FIELDS = ("source_id", "ra", "dec", "phot_g_mean_mag")
ROW_LIMIT = 30000


def query_batch(targets):
    predicates = [
        f"'t' = q3c_radial_query(ra,dec,{ra:.8f},{dec:.8f},{RADIUS_DEG:.12f})"
        for _, ra, dec in targets
    ]
    query = f"SELECT {','.join(FIELDS)} FROM {TABLE} WHERE " + " OR ".join(predicates)
    form = urlencode({
        "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "MAXREC": ROW_LIMIT, "QUERY": query,
    }).encode()
    request = Request(TAP_URL, data=form)
    with urlopen(request, timeout=45) as response:
        data = response.read().decode("utf-8-sig")
    rows = csv.DictReader(io.StringIO(data))
    if tuple(rows.fieldnames or ()) != FIELDS:
        raise ValueError(f"Gaia TAP returned an unexpected result: {data[:400]}")
    sources = list(rows)
    if len(sources) >= ROW_LIMIT:
        raise ValueError("Gaia TAP may have truncated a batch. Reduce --batch-size.")
    return sources


def unit_vectors(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack((np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)))


def main():
    parser = argparse.ArgumentParser(description="Fetch Gaia DR3 neighbors in 20-arcsecond cones from NOIRLab TAP.")
    parser.add_argument("targets", type=Path, help="VOTable created by gaia_targets.py")
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    targets = [
        (int(row[0].text), float(row[1].text), float(row[2].text))
        for row in ET.parse(args.targets).findall(".//{*}TR")
    ]
    batches = [targets[start:start + args.batch_size] for start in range(0, len(targets), args.batch_size)]
    found = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, sources in enumerate(pool.map(query_batch, batches), start=1):
            found.update((row["source_id"], row) for row in sources)
            if index % 10 == 0 or index == len(batches):
                print(f"Gaia batches: {index}/{len(batches)}; unique sources: {len(found)}", flush=True)
    sources = list(found.values())
    if not sources:
        raise ValueError("No Gaia sources were returned.")
    tree = cKDTree(unit_vectors([float(row["ra"]) for row in sources], [float(row["dec"]) for row in sources]))
    vectors = unit_vectors([row[1] for row in targets], [row[2] for row in targets])
    radius = 2 * np.sin(np.radians(RADIUS_DEG) / 2)
    cones = tree.query_ball_point(vectors, radius, return_sorted=True)
    with args.output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("kepid", *FIELDS))
        writer.writeheader()
        for (kepid, _, _), matches in zip(targets, cones):
            for index in sorted(matches, key=lambda item: int(sources[item]["source_id"])):
                writer.writerow({"kepid": kepid, **sources[index]})
    print(f"Wrote {sum(map(len, cones))} matches for {sum(bool(cone) for cone in cones)}/{len(targets)} targets.")


if __name__ == "__main__":
    main()
