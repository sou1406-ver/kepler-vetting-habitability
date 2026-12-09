import argparse
import hashlib
from collections import Counter
from pathlib import Path

from config import LABEL_COLUMN, LABELS
from download_toi import TOI_LABELS, load_toi
from evaluate_screening import ACTIONS, csv_rows, read_json
from habitable_zone import write_rows


IDENTITY = ("mission", "object_id", "catalog_disposition", "source_sha256")
SCREENING = ("screening_score", "screening_action", "screening_evidence")
PHYSICAL = (
    "assessment", "radius_earth", "insolation_earth", "stellar_teff_k", "stellar_logg",
    "nominal_conservative_hz", "nominal_optimistic_hz", "in_atmospheric_shortlist",
    "uncertainty_status", "uncertainty_method", "valid_draw_fraction",
    "draw_fraction_conservative_hz", "draw_fraction_optimistic_hz",
    "draw_fraction_conservative_hz_and_radius_le_1_6", "draw_fraction_optimistic_hz_and_radius_le_1_6",
)
CLUSTER = ("cluster", "pc1", "pc2")
FIELDS = (*IDENTITY, *SCREENING, *PHYSICAL, *CLUSTER, "status_reason")


def object_key(row):
    return row["mission"], row["object_id"]


def indexed(rows, key):
    records = {key(row): row for row in rows}
    if len(records) != len(rows):
        raise ValueError("Duplicate identifiers in a source catalog or result table.")
    return records


def identities(raw_dir, split):
    source = raw_dir / split["source_file"]
    if hashlib.sha256(source.read_bytes()).hexdigest() != split["source_sha256"]:
        raise ValueError("The Kepler CSV does not match its frozen snapshot.")
    koi = csv_rows(source)
    manifest, toi = load_toi(raw_dir)
    rows = [dict(zip(IDENTITY, ("Kepler", row["kepoi_name"], row[LABEL_COLUMN], split["source_sha256"]))) for row in koi]
    rows.extend(dict(zip(IDENTITY, ("TESS", row["toi"], row["tfopwg_disp"], manifest["source_sha256"]))) for row in toi)
    holdout = {("Kepler", koi[index]["kepoi_name"]) for index in split["test_indices"]}
    return rows, holdout


def is_confirmed(row):
    labels = LABELS if row["mission"] == "Kepler" else TOI_LABELS
    return labels.get(row["catalog_disposition"]) == 0


def missing_reasons(row, holdout):
    reasons = []
    disposition = row["catalog_disposition"]
    if not disposition:
        reasons.append("chưa có nhãn danh mục")
    if not row["screening_score"]:
        reasons.append("test chưa chấm" if object_key(row) in holdout else "chưa có kết quả sàng lọc")
    assessment = row["assessment"]
    if not assessment:
        false_positive = disposition in {"FALSE POSITIVE", "FP", "FA"}
        reasons.append("ngoài phạm vi phần này" if false_positive else "chưa xác nhận")
    elif assessment == "missing_or_invalid_measurements":
        reasons.append("thiếu thông số vật lý hoặc thông số không hợp lệ")
    elif assessment in {"stellar_temperature_out_of_range", "outside_dwarf_logg_screen"}:
        reasons.append("ngoài phạm vi phần này")
    elif row["uncertainty_status"] == "incomplete_error_bars":
        reasons.append("thiếu thanh sai số để mô phỏng")
    elif row["uncertainty_status"] == "too_many_out_of_domain_draws":
        reasons.append("quá nhiều lượt mô phỏng ngoài miền")
    return " | ".join(reasons) if reasons else "đủ kết quả"


def validate(rows, expected, holdout, holdout_scored):
    reference = indexed(expected, object_key)
    actual = indexed(rows, object_key)
    if reference.keys() != actual.keys():
        missing = len(reference.keys() - actual.keys())
        unexpected = len(actual.keys() - reference.keys())
        raise ValueError(f"Catalog coverage differs from the snapshots: missing {missing}, unexpected {unexpected}.")
    if any(tuple(row) != FIELDS for row in rows):
        raise ValueError("Unexpected acceptance table schema.")
    for key, row in actual.items():
        if any(row[field] != reference[key][field] for field in IDENTITY):
            raise ValueError(f"Catalog label or snapshot mismatch: {key}")
        scored = bool(row["screening_score"])
        if scored != (holdout_scored or key not in holdout):
            raise ValueError(f"Unexpected screening coverage: {key}")
        if scored and (row["screening_action"] not in ACTIONS or not row["screening_evidence"]):
            raise ValueError(f"Invalid screening action or evidence: {key}")
        if not scored and (row["screening_action"] or row["screening_evidence"]):
            raise ValueError(f"Screening action or evidence is present without a score: {key}")
        if scored and not 0 <= float(row["screening_score"]) <= 1:
            raise ValueError(f"Screening score outside [0, 1]: {key}")
        if key in holdout and scored and row["screening_evidence"] != "kepler_holdout":
            raise ValueError(f"Unexpected evidence for a Kepler holdout row: {key}")
        if bool(row["assessment"]) != is_confirmed(row):
            raise ValueError(f"Physical assessment must follow the catalog disposition: {key}")
        if row["assessment"] == "evaluated" and any(row[field] == "" for field in CLUSTER):
            raise ValueError(f"An evaluated object is missing cluster information: {key}")
        reason = missing_reasons(row, holdout)
        if row["status_reason"] != reason or (reason == "đủ kết quả" and any(value == "" for value in row.values())):
            raise ValueError(f"Missing or invalid explanation for incomplete results: {key}")
    return Counter((row["mission"], row["catalog_disposition"]) for row in rows)


def build(results_dir, expected, holdout):
    development = indexed(csv_rows(results_dir / "kepler_two_stage_catalog.csv"), lambda row: row["kepoi_name"])
    test_path = results_dir / "kepler_test_predictions.csv"
    test = indexed(csv_rows(test_path), lambda row: row["object_id"]) if test_path.exists() else {}
    if test_path.exists() and test.keys() != {object_id for _, object_id in holdout}:
        raise ValueError("The scored Kepler holdout must match the frozen split.")
    tess = indexed(csv_rows(results_dir / "tess_screening_predictions.csv"), lambda row: row["object_id"])
    physical = indexed(csv_rows(results_dir / "habitability_assessments.csv"), object_key)
    clusters = indexed(csv_rows(results_dir / "habitability_clusters.csv"), object_key)
    if physical.keys() != {object_key(row) for row in expected if is_confirmed(row)}:
        raise ValueError("Physical results must cover exactly the confirmed objects in the two snapshots.")
    if clusters.keys() != {key for key, row in physical.items() if row["assessment"] == "evaluated"}:
        raise ValueError("Clusters must cover exactly the objects that passed physical eligibility checks.")
    combined = []
    for identity in expected:
        mission, object_id = key = object_key(identity)
        scores = test.get(object_id, development[object_id]) if mission == "Kepler" else tess[object_id]
        measurements = physical.get(key, {})
        if measurements and any(measurements[field] != identity[field] for field in IDENTITY):
            raise ValueError(f"Physical results refer to a different catalog entry: {key}")
        row = {**identity, **{field: scores.get(field, "") for field in SCREENING},
               **{field: measurements.get(field, "") for field in PHYSICAL},
               **{field: clusters.get(key, {}).get(field, "") for field in CLUSTER}}
        row["status_reason"] = missing_reasons(row, holdout)
        combined.append(row)
    return combined


def main():
    parser = argparse.ArgumentParser(description="Build or verify the shared Kepler and TESS acceptance table.")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--split", type=Path, default=Path("data/splits/cv_folds.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    expected, holdout = identities(args.raw_dir, read_json(args.split))
    path = args.results_dir / "acceptance_catalog.csv"
    scored = (args.results_dir / "kepler_test_predictions.csv").exists()
    rows = csv_rows(path) if args.check else build(args.results_dir, expected, holdout)
    counts = validate(rows, expected, holdout, scored)
    if not args.check:
        write_rows(path, rows, FIELDS)
    print(f"Validated {len(rows):,} rows in {path}")
    for (mission, label), count in sorted(counts.items()):
        print(f"{mission:6} {label or '(unlabelled)':14} {count:5}")


if __name__ == "__main__":
    main()
