"""Report extreme errors and borderline decisions using the original test scores."""
import numpy as np
import pandas as pd
from common import write_csv
from explain import feature_groups, inputs, report_args

LABELS = {"missed_pc": "Bỏ sót PC", "false_pc": "Nhầm thành PC", "borderline": "Gần ngưỡng"}


def select_cases(pred, cutoff):
    score = pred.p_planet
    missed = score[(pred.y_true == 1) & (score < cutoff)].nsmallest(5)
    false = score[(pred.y_true == 0) & (score >= cutoff)].nlargest(5)
    near = (score - cutoff).abs().nsmallest(3)
    return [(kind, key) for kind, series in zip(LABELS, (missed, false, near), strict=True)
            for key in series.index]


def note(period, local):
    notes = []
    if period < 1:
        notes.append("Chu kỳ < 1 ngày")
    if period > 100:
        notes.append("Chu kỳ > 100 ngày")
    if local[97:104].min() > -0.1:
        notes.append("Đáy 7 ô giữa > −0,1")
    if np.abs(local - local[::-1]).mean() > 0.2:
        notes.append("Bất đối xứng local > 0,2")
    return "; ".join(notes)


def main(argv=None):
    args = report_args(__doc__, argv)
    data, idx, hashes, policy, pred = inputs(args)
    report = args.report_dir
    matches = pd.read_csv(args.results_dir / "compare_part1.csv", dtype=str).set_index("tce_id")
    if any(not matches[k].eq(v).all() for k, v in hashes.items()):
        raise ValueError("Comparison belongs to a different run")
    names = [name for cols in feature_groups(policy.get("transit_features", False)).values() for name in cols]
    with np.load(report / "shap_by_phase.npz", allow_pickle=False) as archive:
        if any(archive[k].item() != v for k, v in hashes.items()):
            raise ValueError("SHAP data belongs to a different run")
        np.testing.assert_array_equal(archive["tce_id"], pred.index.to_numpy())
        indices, values = archive["feature_indices"], archive["contributions"]
    rows = []
    lines = [
        "# Các trường hợp cần xem lại trên DR24", "",
        f"Ngưỡng PC là {policy['threshold']}. Ba ca gần ngưỡng có thể được phân loại đúng.",
        "SHAP dương làm tăng log-odds của PC, SHAP âm làm giảm. Chỉ hiển thị cột có đúng dấu.",
        "Điểm KOI cao nghiêng về tín hiệu giả. Dấu — cho biết không có dữ liệu hoặc quy tắc phù hợp.",
        "Ghi chú mô tả chuỗi đã chuẩn hóa. Bất đối xứng là trung bình độ lệch tuyệt đối giữa chuỗi và bản đảo chiều.",
        "", "| Nhóm | TCE / Sao | Nhãn | p(PC) | Chu kỳ (ngày) | Đẩy về PC | Đẩy về AFP/NTP | KOI / Nhãn / Điểm phần 1 | Ghi chú |",
        "|---|---|---|---:|---:|---|---|---|---|",
    ]
    for kind, key in select_cases(pred, policy["threshold"]):
        i = pred.index.get_loc(key)
        row = pred.loc[key]
        local = data["local_view"][idx["test"][i]]
        effects = list(zip(indices[i], values[i], strict=True))
        positive, negative = [
            "; ".join(f"{names[j]} ({v:+.2f})" for j, v in effects if v * sign > 0)
            for sign in (1, -1)
        ]
        obj = matches.loc[key] if key in matches.index else {}
        koi = {k: obj.get(k, "") for k in ("kepoi_name", "koi_disposition", "screening_score")}
        comment = note(row.tce_period, local)
        rows.append(dict(case=kind, tce_id=key, kepid=int(row.kepid), av_training_set=row.av_training_set,
                         p_planet=row.p_planet, tce_period=row.tce_period, shap_to_pc=positive,
                         shap_to_non_pc=negative, **koi, note=comment))
        cells = [LABELS[kind], f"{key}<br>{row.kepid}", row.av_training_set, f"{row.p_planet:.6f}",
                 f"{row.tce_period:.6f}", positive.replace("; ", "<br>"), negative.replace("; ", "<br>"),
                 "<br>".join(koi.values()) if koi["kepoi_name"] else "", comment]
        lines.append("| " + " | ".join(cell or "—" for cell in cells) + " |")
    write_csv(report / "error_cases.csv", rows, hashes)
    (report / "error_cases.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
