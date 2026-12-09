import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.request import urlopen


TOI_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+*+from+toi+order+by+toi&format=csv"
TOI_MANIFEST = "toi_snapshot.json"
TOI_LABELS = {"CP": 0, "KP": 0, "FP": 1, "FA": 1}
TOI_CANDIDATES = {"PC", "APC"}


def parse_toi(payload):
    with io.StringIO(payload.decode("utf-8-sig"), newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"toi", "tid", "tfopwg_disp"} <= set(reader.fieldnames or ()):
            raise ValueError("NASA TAP response does not contain the TOI schema.")
        rows = list(reader)
    keys = {row["toi"] for row in rows}
    if not keys or "" in keys or len(keys) != len(rows):
        raise ValueError("TOI snapshot must have one row per nonempty TOI identifier.")
    return rows


def load_toi(raw_dir):
    manifest = json.loads((raw_dir / TOI_MANIFEST).read_text(encoding="utf-8"))
    payload = (raw_dir / manifest["source_file"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["source_sha256"]:
        raise ValueError("The TOI CSV does not match its snapshot manifest.")
    return manifest, parse_toi(payload)


def main():
    parser = argparse.ArgumentParser(description="Save an immutable NASA TAP TOI snapshot.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--date", type=date.fromisoformat)
    args = parser.parse_args()
    saved_date = args.date or datetime.now(timezone(timedelta(hours=7))).date()
    source = args.raw_dir / f"toi_{saved_date.isoformat()}.csv"
    manifest_path = args.raw_dir / TOI_MANIFEST
    if manifest_path.exists():
        parser.error(f"A TOI snapshot already exists at {manifest_path}. Use a separate raw directory for a new snapshot.")
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    # Validate a downloaded response before writing. An existing CSV can recover an interrupted manifest write.
    if source.exists():
        payload = source.read_bytes()
    else:
        with urlopen(TOI_URL, timeout=90) as response:
            payload = response.read()
        parse_toi(payload)
        with source.open("xb") as handle:
            handle.write(payload)
    rows = parse_toi(payload)
    manifest = {
        "source_file": source.name,
        "source_url": TOI_URL,
        "source_sha256": hashlib.sha256(payload).hexdigest(),
        "signals": len(rows),
        "catalog_label_counts": dict(sorted(Counter(row["tfopwg_disp"] for row in rows).items())),
    }
    with manifest_path.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
