"""Join saved actions and local TreeSHAP contributions by Kepler object ID."""
import numpy as np

from config import FEATURE_GROUPS, GROUP_COLUMN, LABEL_COLUMN, LABELS
from evaluate_screening import FLAG, FOLLOW_UP, MANUAL, read_json
from explain_model import REPORT, RESULTS, holdout
from habitable_zone import write_rows

ACTIONS_VI = {FLAG: "Gắn cờ", FOLLOW_UP: "Theo dõi", MANUAL: "Xem thủ công"}


def select_cases(test, predictions, cutoff):
    scores = np.array([float(p["screening_score"]) for p in predictions])
    actions = np.array([p["screening_action"] for p in predictions])
    labels = np.array([LABELS[r[LABEL_COLUMN]] for r in test])
    flagged = np.flatnonzero((labels == 0) & (actions == FLAG))
    follow = np.flatnonzero((labels == 1) & (actions == FOLLOW_UP))
    pool = follow if follow.size else np.flatnonzero(labels == 1)
    manual = np.flatnonzero(actions == MANUAL)
    print(f"Confirmed flagged: {flagged.size}, false positives prioritized: {follow.size}, manual: {manual.size}")
    return [*flagged, *sorted(pool, key=scores.__getitem__)[:5],
            *sorted(manual, key=lambda i: abs(scores[i] - cutoff))[:3]]


def note(row, cutoff):
    notes = []
    if float(row["koi_model_snr"] or "nan") <= cutoff:
        notes.append(f"SNR ≤ {cutoff:g}")
    if float(row["koi_prad"] or "nan") > 15:
        notes.append("Bán kính > 15 R⊕")
    missing = sum(not row[name].strip() for name in FEATURE_GROUPS["G4"])
    if missing:
        notes.append(f"Thiếu {missing} cột G4")
    return ", ".join(notes) or "—"


def main():
    policy = read_json(RESULTS / "frozen_policy.json")
    _, test, predictions = holdout(policy)
    with np.load(REPORT / "shap_test.npz") as archive:
        np.testing.assert_array_equal(archive["object_id"], [r["kepoi_name"] for r in test])
        np.testing.assert_array_equal(archive["features"], policy["features"])
        values = archive["values"]
    fields = ("kepoi_name", GROUP_COLUMN, LABEL_COLUMN, "koi_model_snr", "koi_prad",
              "koi_period", *FEATURE_GROUPS["G4"])
    cases = []
    lines = [
        "| KOI | Nhãn gốc | Điểm | Hành động | Đẩy về phía giả (top 3) | Đẩy về phía thật (top 3) | Ghi chú |",
        "|---|---|---:|---|---|---|---|",
    ]
    for i in select_cases(test, predictions, policy["binary_threshold"]):
        row, pred = test[i], predictions[i]
        case = {key: row[key] for key in fields}
        case.update(screening_score=pred["screening_score"], screening_action=pred["screening_action"])
        strongest = []
        for direction, sign in (("false", 1), ("confirmed", -1)):
            indices = [j for j in np.argsort(-sign * values[i]) if sign * values[i, j] > 0]
            contributions = []
            for rank in range(3):
                j = indices[rank] if rank < len(indices) else None
                name = policy["features"][j] if j is not None else ""
                prefix = f"toward_{direction}_{rank + 1}"
                case[prefix + "_feature"] = name
                case[prefix + "_shap"] = values[i, j] if name else ""
                case[prefix + "_raw"] = row[name] if name else ""
                if name:
                    contributions.append(f"{name} ({values[i, j]:+.2f})")
            strongest.append("; ".join(contributions) or "—")
        case["note"] = note(row, policy["low_snr_cutoff"])
        cases.append(case)
        lines.append("| " + " | ".join([row["kepoi_name"], row[LABEL_COLUMN],
                     f"{float(pred['screening_score']):.6g}", ACTIONS_VI[pred["screening_action"]],
                     *strongest, case["note"]]) + " |")
    write_rows(REPORT / "error_cases.csv", cases, tuple(cases[0]))
    (REPORT / "error_cases.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
