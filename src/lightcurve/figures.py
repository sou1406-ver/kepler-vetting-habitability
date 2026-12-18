"""Render DR24 figures from saved scores, views and attributions."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import read
from error_cases import LABELS
from explain import inputs, report_args
from sklearn.metrics import precision_recall_curve, roc_curve

BLUE, TEAL, GOLD, RED, INK = "#2664A6", "#007970", "#F4BA52", "#BC462C", "#162D45"
COLORS = {"PC": TEAL, "AFP": RED, "NTP": BLUE}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#B6C3CF",
    "legend.frameon": False, "axes.axisbelow": True, "grid.color": "#DFE7EF",
})


def panel(title, subtitle, size=(9, 5.4), rows=1, cols=1):
    fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False)
    fig.subplots_adjust(top=1 - 1.22 / size[1], bottom=.8 / size[1], left=.11, right=.96,
                        hspace=.72, wspace=.28)
    fig.text(.055, 1 - .43 / size[1], title, size=18, weight="bold")
    fig.text(.055, 1 - .78 / size[1], subtitle, size=10, color="#465E73")
    for ax in axes.flat:
        ax.grid(axis="y")
    return fig, axes.ravel()


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=.25)
    plt.close(fig)


def matrix(ax, counts, labels, xlabel, ylabel):
    frac = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    ax.grid(False)
    ax.imshow(frac, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (i, j), n in np.ndenumerate(counts):
        color = "white" if frac[i, j] > .55 else INK
        ax.text(j, i - .08, str(n), ha="center", va="center", color=color, weight="bold", size=20)
        ax.text(j, i + .15, f"{frac[i,j]:.1%}", ha="center", va="center", color=color, size=12)
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set(xlabel=xlabel, ylabel=ylabel)


def diagnostics(folder, pred, policy, metrics):
    y, scores = pred.y_true, pred.p_planet
    sub = f"Kepler DR24  •  {len(y)} tín hiệu test  •  Lớp dương là PC"
    fig, (ax,) = panel("Độ chính xác và độ bao phủ", sub)
    precision, recall, _ = precision_recall_curve(y, scores)
    ax.step(recall, precision, where="post", lw=2.4, color=TEAL, label=f"AP = {metrics['average_precision']:.4f}")
    ax.axhline(y.mean(), ls="--", color=INK, label=f"Tỷ lệ PC  {y.mean():.1%}")
    ax.set(xlabel="Độ bao phủ (Recall)", ylabel="Độ chính xác (Precision)", xlim=(0, 1.005), ylim=(0, 1.025))
    ax.legend(loc="lower left")
    save(fig, folder, "pr_curve_test")

    fig, (ax,) = panel("Đường ROC của mô hình đường cong ánh sáng", sub)
    fpr, tpr, _ = roc_curve(y, scores)
    ax.plot(fpr, tpr, color=BLUE, lw=2.4, label=f"AUC = {metrics['roc_auc']:.4f}")
    ax.plot([0, 1], [0, 1], ls="--", color=INK, label="Phân loại ngẫu nhiên")
    ax.set(xlabel="Tỷ lệ dương tính giả", ylabel="Tỷ lệ dương tính thật", xlim=(-.008, 1), ylim=(0, 1.025))
    ax.legend(loc="lower right")
    save(fig, folder, "roc_curve_test")

    cutoff = policy["threshold"]
    fig, (ax,) = panel("Ma trận nhầm lẫn trên tập test", f"Ngưỡng PC {cutoff:.6f}  •  Tỷ lệ tính theo từng hàng")
    fig.subplots_adjust(left=.21)
    matrix(ax, np.array(metrics["confusion_matrix"]), ["AFP/NTP", "PC"], "Dự đoán", "Nhãn DR24")
    save(fig, folder, "confusion_test")

    fig, (ax,) = panel("Phân bố điểm ứng viên theo nhãn gốc", sub, (10, 6))
    for label, color in COLORS.items():
        series = scores[pred.av_training_set == label]
        ax.hist(series, bins=np.linspace(0, 1, 41), color=color, histtype="step", lw=2,
                label=f"{label}  (n = {len(series)})", log=True)
    ax.axvline(cutoff, color=INK, ls="--", label=f"Ngưỡng {cutoff:.6f}")
    ax.set(xlabel="Điểm p(PC)", ylabel="Số tín hiệu (thang log)", xlim=(-.01, 1.01))
    ax.legend(loc="upper center", ncol=2, facecolor="white", frameon=True, framealpha=.96)
    save(fig, folder, "score_hist_test")


def validation(folder, root, policy, split):
    lazy = pd.read_csv(root / "lazypredict_models.csv")
    best = lazy[lazy.status == "ok"].nlargest(10, "f1_pc")
    names = ["FLAML · " + policy["class"]] + best.model.tolist()
    fig, (ax,) = panel("So sánh trên tập validation", "10 mô hình LazyPredict có F1 PC cao nhất với đủ chỉ số và mô hình FLAML được chọn", (12, 8))
    fig.subplots_adjust(left=.28, bottom=.21, right=.95)
    ax.grid(False)
    ax.grid(axis="x")
    pos = np.arange(len(names))
    for key, col, offset, color, label in [
        ("f1", "f1_pc", -.17, BLUE, "F1 lớp PC"),
        ("average_precision", "average_precision", .17, TEAL, "AP")
    ]:
        scores = [policy["validation"][key], *best[col]]
        bars = ax.barh(pos + offset, scores, .3, color=color, label=label)
        ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=9)
    ax.set_yticks(pos, names)
    ax.set(xlim=(0, 1.12), xticks=np.arange(0, 1.01, .2))
    ax.invert_yaxis()
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, -.05))
    fig.text(.055, .045, f"F1 dùng dự đoán mặc định của LazyPredict (thường 0,5 với xác suất, 0 với điểm quyết định). "
             f"FLAML tối ưu ngưỡng {policy['threshold']:.6f}.", size=9)
    save(fig, folder, "model_comparison")

    fig, (ax,) = panel("Tỷ lệ ứng viên PC theo tập", "Các tập tách theo sao  •  Tỷ lệ lớp là một yếu tố khi diễn giải F1")
    counts = [split["counts"][k] for k in ("train", "validation", "test")]
    bars = ax.bar(["Train", "Validation", "Test"], [c["pc_fraction"] for c in counts],
                  width=.55, color=[BLUE, TEAL, GOLD])
    ax.bar_label(bars, labels=[f"{c['pc_fraction']:.1%}   ({c['pc']}/{c['tce']})" for c in counts], padding=7)
    ax.set_ylim(0, min(1.2, max(c["pc_fraction"] for c in counts) * 1.28))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=1))
    save(fig, folder, "split_distribution")


def attributions(folder, report):
    groups = pd.read_csv(report / "group_importance.csv").sort_values("share_pct")
    fig, (left, right) = panel("Năm nhóm đặc trưng của đường cong ánh sáng",
                               "Tổng độ lớn SHAP theo nhóm và mức giảm AP khi hoán vị đồng thời các cột trong nhóm (10 lần)",
                               (12, 5.8), cols=2)
    fig.subplots_adjust(left=.16, wspace=.21)
    y = np.arange(len(groups))
    bars = left.barh(y, groups.share_pct, color=TEAL, height=.55)
    left.set_yticks(y, groups.group)
    left.set_xlabel("Tỷ trọng tổng mean |SHAP|")
    left.set_xlim(0, max(groups.share_pct.max() * 1.23, 1))
    left.bar_label(bars, labels=[f"{x:.1f}%" for x in groups.share_pct], padding=4)
    right.barh(y, groups.ap_drop_mean, xerr=groups.ap_drop_std, color=BLUE, height=.55, capsize=4)
    right.axvline(0, color=INK, lw=.8)
    right.set_yticks(y, [])
    right.set_xlabel("Mức giảm AP trung bình ± 1 độ lệch chuẩn")
    for ax in (left, right):
        ax.grid(False)
        ax.grid(axis="x")
    save(fig, folder, "group_importance")

    fig, axes = panel("Độ quan trọng dọc theo pha", "Trung bình |SHAP| trên tập test  •  Vạch đứt đánh dấu tâm quá cảnh",
                      (11, 8), rows=2)
    with np.load(report / "shap_by_phase.npz", allow_pickle=False) as arr:
        for ax, group, axis, color in zip(axes, ("global_raw", "local_raw"),
                ("Pha toàn chu kỳ (đơn vị chu kỳ)", "Vị trí trong cửa sổ cục bộ (chuẩn hóa)"), (BLUE, TEAL)):
            y = arr[group]
            x = (np.arange(y.size) - y.size // 2) / (y.size if group == "global_raw" else 100)
            ax.plot(x, y, color=color, lw=1.4)
            ax.fill_between(x, y, color=color, alpha=.18)
            ax.axvline(0, color=INK, ls="--", lw=1)
            ax.set(xlabel=axis, ylabel="Mean |SHAP|", xlim=(x[0], x[-1]), ylim=(0, None))
    save(fig, folder, "shap_by_phase")


def views(folder, pred, data, test, cutoff):
    good = []
    for label in COLORS:
        subset = pred[(pred.av_training_set == label) & ((pred.p_planet >= cutoff) == pred.y_true)]
        good.extend((key, "Đúng") for key in subset.index[:2])
    cases = pd.read_csv(folder.parent / "error_cases.csv")
    errors = [(r.tce_id, LABELS[r.case]) for r in cases.itertuples()]
    for rows, name, title in [(good, "example_views", "Các tín hiệu phân loại đúng"),
                               (errors, "error_views", "Các ca phân loại sai và sát ngưỡng")]:
        if not rows:
            continue
        fig, axes = panel(title, "Trái · Toàn chu kỳ     /     Phải · Cửa sổ cục bộ     •     Độ sáng đã chuẩn hóa theo từng chuỗi",
                          (13, 2 + 2.05 * len(rows)), rows=len(rows), cols=2)
        fig.subplots_adjust(left=.075, wspace=.18)
        for i, (key, kind) in enumerate(rows):
            item = pred.loc[key]
            j = test[pred.index.get_loc(key)]
            for ax, field in zip(axes[2*i:2*i+2], ("global_view", "local_view")):
                v = data[field][j]
                x = np.arange(v.size) - v.size // 2
                ax.plot(x, v, lw=.9, color=COLORS[item.av_training_set])
                ax.axvline(0, ls="--", color=INK, lw=.75)
                ax.set_title(f"{kind}  ·  {key}  ·  {item.av_training_set}  ·  p(PC) = {item.p_planet:.6f}", size=10)
                ax.set_xlim(x[0], x[-1])
                ax.tick_params(labelsize=8)
        for ax in axes[-2:]:
            ax.set_xlabel("Vị trí ô so với tâm quá cảnh")
        save(fig, folder, name)


def comparison(folder, root):
    summary = read(root / "compare_part1.json")
    pairs = pd.read_csv(root / "compare_part1.csv", float_precision="round_trip")
    if len(pairs) != summary["n"] or not pairs.kepoi_name.is_unique:
        raise ValueError("Inconsistent KOI intersection")
    fig, (ax, table) = panel("Đối chiếu trên các KOI chung",
                             f"{summary['n']} KOI  •  Lớp dương là tín hiệu giả  •  Khoảng tin cậy 95% theo sao",
                             (13, 6), cols=2)
    fig.subplots_adjust(left=.07, wspace=.34, bottom=.23)
    for i, (part, label, color) in enumerate([("part1", "Phần 1 · Bảng", BLUE), ("part2", "Phần 2 · Đường cong", TEAL)]):
        stats = summary[part]
        for j, metric in enumerate(("f1", "ap", "auc")):
            val = stats[metric]
            lo, hi = stats["bootstrap"]["ci95"][metric]
            y = 2-j + (.15 if i == 0 else -.15)
            ax.hlines(y, lo, hi, lw=3, color=color)
            ax.plot(val, y, "o", color=color, label=label if j == 0 else None)
            ax.annotate(f"{val:.4f}", (lo, y), xytext=(-6, 0), textcoords="offset points",
                        ha="right", va="center", size=9, color=color)
    ax.set_yticks([2, 1, 0], ["F1", "AP", "AUC"])
    ax.margins(x=.28, y=.15)
    ax.set_xlim(right=1.01)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2, fontsize=9)
    counts = np.zeros((2, 2), int)
    wrong = [(pairs[col].to_numpy() > .5) != pairs.y_true.to_numpy()
             for col in ("screening_score", "score_lightcurve_fp")]
    np.add.at(counts, tuple(w.astype(int) for w in wrong), 1)
    if counts[0, 1] + counts[1, 0] != summary["disagreements"]:
        raise ValueError("Disagreement count mismatch")
    matrix(table, counts, ["Đúng", "Sai"], "Phần 2 · Đường cong", "Phần 1 · Bảng")
    table.set_title("Số KOI và tỷ lệ theo hàng", size=11)
    save(fig, folder, "part1_vs_part2")


def main(argv=None):
    args = report_args(__doc__, argv)
    data, idx, _, policy, pred = inputs(args)
    root = args.results_dir
    folder = args.report_dir / "figures"
    folder.mkdir(exist_ok=True)
    diagnostics(folder, pred, policy, read(root / "test_metrics.json"))
    validation(folder, root, policy, read(args.split))
    attributions(folder, folder.parent)
    views(folder, pred, data, idx["test"], policy["threshold"])
    comparison(folder, root)


if __name__ == "__main__":
    main()
