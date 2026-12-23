"""Merge per-star archives in notebook order, with an auditable exclusion manifest."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from common import RESULTS, save, sha
from features import load_data
from preprocess import load_catalog


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--npz", type=Path, required=True)
    p.add_argument("--results-dir", type=Path, default=RESULTS)
    p.add_argument("--allow-missing", action="store_true")
    args = p.parse_args(argv)
    catalog = load_catalog(args.catalog)
    stars_dir = args.work_dir / "stars"
    ids = sorted(map(int, catalog.kepid.unique()))
    missing = [k for k in ids if not (stars_dir / f"{k}.npz").is_file()]
    args.work_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"kepid": missing}).to_csv(args.work_dir / "missing_stars.csv", index=False)
    if missing and not args.allow_missing:
        raise ValueError(f"Missing {len(missing)} stars. See missing_stars.csv")
    manifest_path = args.results_dir / ("pilot_manifest.json" if missing else "manifest.json")
    target = args.npz.with_name("astronet_pilot.npz") if missing else args.npz
    if target.exists() or manifest_path.exists():
        raise FileExistsError("Merged data or manifest already exists")
    excluded, blocks = [], []
    for k, rows in catalog.groupby("kepid"):
        path = stars_dir / f"{k}.npz"
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as z:
            dropped = json.loads(z["excluded"].item())
            excluded.extend(dict(kepid=int(k), tce_id=t, reason=r) for t, r in dropped)
            kept = []
            if "y" in z:
                block = {name: z[name] for name in z.files if name not in ("excluded", "split")}
                if "transit_depth" not in block:
                    raise ValueError(f"Star {k} has no transit_depth. Preprocess again in a new --work-dir")
                kept = block["tce_id"].tolist()
                expected = rows.set_index("tce_id").loc[kept]
                for name in (
                    "kepid",
                    "tce_plnt_num",
                    "av_training_set",
                    "tce_period",
                    "tce_time0bk",
                    "tce_duration",
                    "split_order",
                ):
                    if not np.array_equal(block[name], expected[name].to_numpy()):
                        raise ValueError(f"Stale star {k}: {name}")
                blocks.append(block)
            if sorted(kept + [t for t, _ in dropped]) != sorted(rows.tce_id):
                raise ValueError(f"TCE mismatch for {k}")
    if not blocks:
        raise ValueError("No usable TCEs")
    data = {key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]}
    order = np.argsort(data["split_order"])
    data = {key: v[order] for key, v in data.items()}
    info = dict(
        catalog_sha256=sha(args.catalog),
        is_complete=not missing,
        catalog_stars=len(ids),
        catalog_tce=len(catalog),
        missing_stars=missing,
        tce=len(order),
        stars=int(np.unique(data["kepid"]).size),
        excluded_count=len(excluded),
    )
    target.parent.mkdir(exist_ok=True, parents=True)
    tmp = target.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data, manifest=np.array(json.dumps(info)))
    if not missing:
        load_data(tmp)
    tmp.replace(target)
    save(manifest_path, dict(**info, npz_sha256=sha(target), excluded=excluded))
    print(target, manifest_path, len(order), "TCEs")


if __name__ == "__main__":
    main()
