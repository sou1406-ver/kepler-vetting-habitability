"""Render report figures from saved results only."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)

from config import LABELS, SEED
from evaluate_screening import ACTIONS, csv_rows, read_json

RESULTS = Path("results")
REPORT = RESULTS / "report"
FIGURES = REPORT / "figures"
BLUE, TEAL, GOLD, RED, INK = "#2664A6", "#007970", "#F4BA52", "#BC462C", "#162D45"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#B6C3CF",
    "legend.frameon": False, "axes.axisbelow": True, "grid.color": "#DFE7EF",
})


def panel(title, subtitle, size=(9, 5.4)):
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(top=.79, bottom=.16, left=.12, right=.96)
    fig.text(.065, .91, title, size=18, weight="bold")
    fig.text(.065, .848, subtitle, size=11, color="#465E73")
    ax.grid(axis="y")
    return ax


def save(ax, name):
    ax.figure.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=.25)
    plt.close(ax.figure)


def curves(y, scores, metrics):
    precision, recall, _ = precision_recall_curve(y, scores)
    ap = average_precision_score(y, scores)
    np.testing.assert_allclose(ap, metrics["ap"], atol=1e-12)
    subtitle = f"Kepler  •  {len(y)} tín hiệu kiểm tra  •  Lớp dương là FALSE POSITIVE"
    ax = panel("Độ chính xác và độ bao phủ", subtitle)
    ax.step(recall, precision, where="post", lw=2.5, color=TEAL, label=f"XGBoost   AP = {ap:.4f}")
    ax.axhline(y.mean(), ls="--", color=INK, label=f"Tỷ lệ lớp dương   {y.mean():.4f}")
    ax.set(xlabel="Độ bao phủ (Recall)", ylabel="Độ chính xác (Precision)",
           xlim=(0, 1.002), ylim=(0, 1.025))
    ax.legend(loc="lower left")
    save(ax, "pr_curve_test")

    fpr, tpr, _ = roc_curve(y, scores)
    ax = panel("Đường ROC của mô hình XGBoost", subtitle)
    ax.plot(fpr, tpr, color=BLUE, lw=2.5, label=f"XGBoost   AUC = {roc_auc_score(y, scores):.4f}")
    ax.plot([0, 1], [0, 1], ls="--", color=INK, label="Phân loại ngẫu nhiên")
    ax.set(xlabel="Tỷ lệ dương tính giả", ylabel="Tỷ lệ dương tính thật",
           xlim=(-.008, 1), ylim=(0, 1.025))
    ax.legend(loc="lower right")
    save(ax, "roc_curve_test")


def decisions(y, scores, actions, metrics, policy):
    cutoff = policy["binary_threshold"]
    cm = confusion_matrix(y, scores > cutoff, labels=[0, 1])
    np.testing.assert_array_equal(cm, metrics["binary_confusion_matrix"])
    ax = panel("Ma trận nhầm lẫn trên Kepler", f"Ngưỡng nhị phân {cutoff:g}  •  Tỷ lệ tính theo từng hàng")
    ax.grid(False)
    fractions = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.figure.subplots_adjust(left=.29, right=.9, bottom=.18)
    for (i, j), n in np.ndenumerate(cm):
        color = "white" if i == j else INK
        ax.text(j, i - .08, str(n), color=color, ha="center", va="center", weight="bold", size=22)
        ax.text(j, i + .15, f"{fractions[i, j]:.1%}", color=color, ha="center", va="center", size=13)
    ax.set_xticks([0, 1], list(LABELS))
    ax.set_yticks([0, 1], list(LABELS))
    ax.set(xlabel="Dự đoán", ylabel="Nhãn thật")
    save(ax, "confusion_test")

    counts = np.array([[np.sum((y == k) & (actions == a)) for a in ACTIONS] for k in LABELS.values()])
    np.testing.assert_array_equal(counts, [[metrics["actions_by_class"][name][a] for a in ACTIONS]
                                          for name in LABELS])
    print("Actions by class:", counts.tolist())
    ax = panel("Ba hành động sàng lọc trên Kepler",
               f"Xem thủ công {counts[:, 1].sum()}/{len(y)} tín hiệu  •  Số trên cột là số ca")
    bottom = np.zeros(2)
    labels = ["Ưu tiên theo dõi", "Xem thủ công", "Gắn cờ nghi giả"]
    for numbers, label, color in zip(counts.T, labels, [TEAL, GOLD, RED]):
        ax.bar([0, 1], numbers, bottom=bottom, width=.5, color=color, label=label)
        for j, n in enumerate(numbers):
            left = color == GOLD
            ax.text(j + (-.28 if left else .28), max(25, bottom[j] + n / 2), str(n),
                    ha="right" if left else "left", va="center", weight="bold",
                    color="#885400" if left else color)
        bottom += numbers
    ax.set_xticks([0, 1], [f"{name}  (n = {int(n)})" for name, n in zip(LABELS, bottom)])
    ax.set(xlim=(-.5, 1.5), ylabel="Số tín hiệu", ylim=(0, bottom.max() * 1.1))
    ax.legend(loc="upper left")
    save(ax, "action_breakdown_test")

    ax = panel("Phân bố điểm nghi giả trên Kepler", "Điểm càng cao, mô hình càng nghiêng về lớp FALSE POSITIVE")
    for (label, k), color in zip(LABELS.items(), [TEAL, RED]):
        ax.hist(scores[y == k], bins=np.linspace(0, 1, 41), color=color, histtype="stepfilled",
                alpha=.72, label=label, log=True)
    for key, label, style in [("follow_up_below", "Ngưỡng dưới", "--"), ("flag_above", "Ngưỡng trên", ":")]:
        limit = policy["thresholds"][key]
        ax.axvline(limit, color=INK, ls=style, lw=2, label=f"{label}  {limit:.6f}")
    ax.set(xlabel="Điểm sàng lọc", ylabel="Số tín hiệu (thang log)", xlim=(-.01, 1.01), ylim=(.75, 1600))
    ax.legend(loc="upper center")
    save(ax, "score_hist_test")


def comparisons(metrics):
    models = csv_rows(RESULTS / "experiment_a_models.csv")
    groups = csv_rows(RESULTS / "experiment_b_features.csv")
    for rows, key, title, name in [
        (models, "model", "So sánh năm mô hình", "model_comparison"),
        (groups, "groups", "Ảnh hưởng của các nhóm đặc trưng", "feature_group_ablation"),
    ]:
        ax = panel(title, "Kepler  •  Trung bình và độ lệch chuẩn qua 5 lượt kiểm định chéo",
                   (10, 5.6 if key == "model" else 7.6))
        ax.figure.subplots_adjust(left=.32, right=.96)
        pos = np.arange(len(rows))
        for metric, color, offset in [("f1", BLUE, -.15), ("ap", RED, .15)]:
            means = [float(r[metric + "_mean"]) for r in rows]
            std = [float(r[metric + "_std"]) for r in rows]
            ax.errorbar(means, pos + offset, xerr=std, fmt="o", ms=6, capsize=4,
                        label=metric.upper(), color=color)
        names = [r[key] if key == "model" else f"{r['model']}   {r[key]}" for r in rows]
        ax.set_yticks(pos, names, fontsize=10)
        ax.invert_yaxis()
        ax.grid(False)
        ax.grid(axis="x")
        ax.legend(ncols=2, loc="lower right", bbox_to_anchor=(1, 1))
        save(ax, name)

    transfer = read_json(RESULTS / "kepler_tess_transfer.json")
    samples = [metrics, transfer["tess_labelled"], transfer["tess_labelled_independent"]]
    ax = panel("Kết quả trên Kepler và TESS",
               "Kepler dùng 29 đặc trưng. Hai mẫu TESS dùng 8 đặc trưng chung với Kepler.")
    for metric, color, offset in [("f1", BLUE, -.17), ("ap", TEAL, .17)]:
        bars = ax.bar(np.arange(3) + offset, [r[metric] for r in samples], .32,
                      color=color, label=metric.upper())
        ax.bar_label(bars, fmt="%.4f", padding=4, size=10)
    ax.set_xticks(range(3), [f"{s}\n{r['signals']} tín hiệu" for s, r in zip(
        ["Kepler kiểm tra", "TESS có nhãn", "TESS loại sao trùng"], samples)])
    ax.set_ylim(0, 1.13)
    ax.legend(ncols=2, loc="upper right")
    save(ax, "tess_transfer")


def explanations():
    groups = csv_rows(REPORT / "group_importance.csv")
    ax = panel("Đóng góp của bốn nhóm đặc trưng", "Tỷ trọng theo tổng giá trị SHAP tuyệt đối trung bình trên Kepler")
    ax.figure.subplots_adjust(left=.32)
    labels = ["Quá cảnh", "Ngôi sao", "Hành tinh suy ra", "Tâm sáng và điểm ảnh"]
    names = [r["group"] + "   " + label for r, label in zip(groups, labels)]
    shares = [float(r["share_pct"]) for r in groups]
    bars = ax.barh(names, shares, color=[TEAL if n == max(shares) else BLUE for n in shares], height=.58)
    ax.bar_label(bars, labels=[f"{share:.1f}%" for share in shares], padding=6)
    ax.grid(False)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=1))
    ax.set_xlim(0, max(shares) * 1.3)
    save(ax, "group_importance")

    with np.load(REPORT / "shap_test.npz") as archive:
        exp = shap.Explanation(values=archive["values"], data=archive["data"],
                               feature_names=archive["features"].tolist())
    np.random.seed(SEED)
    ax = shap.plots.beeswarm(exp, max_display=15, group_remaining_features=False, show=False,
                             plot_size=(10, 8), color_bar_label="Giá trị sau tiền xử lý")
    ax.figure.axes[-1].set_yticks([0, 1], ["Thấp", "Cao"])
    ax.set_title("15 đặc trưng ảnh hưởng nhiều nhất trên Kepler", loc="left", weight="bold", pad=18)
    ax.set_xlabel("Giá trị SHAP (log-odds)   •   Số dương nghiêng về tín hiệu giả")
    save(ax, "shap_summary")


def main():
    FIGURES.mkdir(exist_ok=True)
    metrics = read_json(RESULTS / "kepler_test_metrics.json")
    policy = read_json(RESULTS / "frozen_policy.json")
    test = csv_rows(RESULTS / "kepler_test_predictions.csv")
    labels = {r["object_id"]: LABELS[r["catalog_disposition"]]
              for r in csv_rows(RESULTS / "acceptance_catalog.csv")
              if r["mission"] == "Kepler" and r["screening_evidence"] == "kepler_holdout"}
    if len(labels) != len(test) or labels.keys() != {r["object_id"] for r in test}:
        raise ValueError("Saved holdout IDs disagree.")
    y = np.array([labels[r["object_id"]] for r in test])
    scores = np.array([float(r["screening_score"]) for r in test])
    actions = np.array([r["screening_action"] for r in test])
    curves(y, scores, metrics)
    decisions(y, scores, actions, metrics, policy)
    comparisons(metrics)
    explanations()


if __name__ == "__main__":
    main()
