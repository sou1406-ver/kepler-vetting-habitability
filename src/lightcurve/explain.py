"""Explain the frozen TCE classifier without changing its stored predictions."""
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from common import SEED, load_run, parser, read, save, sha, versions, write_csv
from features import TRANSIT, evaluation_array, training_arrays
from scipy.special import expit
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits


def feature_groups(transit=False):
    """Mirror features.make_features, with zero-based bin indices."""
    stats = [f"q{q:02}" for q in (1, 5, 10, 25, 75, 90, 95, 99)] + [
        "mean", "std", "mean_abs_diff", "std_diff", "asymmetry", "below_neg_0.5", "below_neg_0.1"
    ]
    groups = {
        "global_raw": [f"global_bin_{i:04}" for i in range(2001)],
        "local_raw": [f"local_bin_{i:03}" for i in range(201)],
        "global_stats": [f"global_{s}" for s in stats],
        "local_stats": [f"local_{s}" for s in stats],
        "local_center": [f"center_{w}_{op}" for w in (3, 7, 15, 31, 61) for op in ("mean", "min")],
    }
    if sum(map(len, groups.values())) != 2242:
        raise ValueError("Expected 2242 feature names")
    if transit:
        groups["transit"] = [f"log10_{name}" for name in TRANSIT]
    return groups


def report_args(description, argv):
    p = parser(description)
    p.add_argument("--report-dir", type=Path, help="Use a fresh directory to reproduce a published report")
    args = p.parse_args(argv)
    if args.report_dir is None:
        args.report_dir = args.results_dir / "report"
    return args


def inputs(args):
    root = args.results_dir
    policy = read(root / "frozen_policy.json")
    metrics = read(root / "test_metrics.json")
    path = root / "test_predictions.csv"
    data, idx, hashes = load_run(args)
    if (metrics["state"] != "complete" or metrics["predictions_sha256"] != sha(path)
            or metrics["policy_sha256"] != sha(root / "frozen_policy.json")
            or metrics["threshold"] != policy["threshold"]
            or any(doc[k] != v for doc in (policy, metrics) for k, v in hashes.items())):
        raise ValueError("Saved predictions, policy, split and NPZ must refer to one complete run")
    pred = pd.read_csv(path, float_precision="round_trip").set_index("tce_id", verify_integrity=True)
    test = idx["test"]
    if len(pred) != len(test) or any(not pred[k].eq(v).all() for k, v in hashes.items()):
        raise ValueError("Invalid prediction file")
    pred = pred.loc[data["tce_id"][test]]
    for key in ("av_training_set", "kepid", "y_true"):
        np.testing.assert_array_equal(pred[key], data["y" if key == "y_true" else key][test])
    pred["tce_period"] = data["tce_period"][test]
    return data, idx, hashes, policy, pred


def main(argv=None):
    import shap
    from learners import restore

    args = report_args(__doc__, argv)
    report = args.report_dir
    if report.exists() and any(report.iterdir()):
        raise FileExistsError(f"Use --report-dir with an empty directory: {report}")
    data, idx, hashes, policy, pred = inputs(args)
    report.mkdir(exist_ok=True, parents=True)
    test = idx["test"]
    transit = policy.get("transit_features", False)
    x = evaluation_array(data, test, transit)
    groups = feature_groups(transit)
    names = [name for columns in groups.values() for name in columns]
    if x.shape[1] != len(names):
        raise ValueError(f"Expected {len(names)} columns, got {x.shape[1]}")
    y = pred.y_true.to_numpy()
    with threadpool_limits(limits=policy["n_jobs"]):
        model = restore(policy).fit(*training_arrays(data, idx["train"], transit))
        pc = list(model.classes_).index(1)
        scores = model.predict_proba(x)[:, pc]
        delta = float(np.max(np.abs(scores - pred.p_planet.to_numpy())))
        print("Maximum score difference", delta, flush=True)
        explanation = shap.TreeExplainer(model)(x)
        values = explanation.values
        if values.shape != x.shape:
            raise ValueError("Expected one raw PC margin per row")
        np.testing.assert_allclose(expit(explanation.base_values + values.sum(axis=1)), scores, atol=1e-6)
        importance = np.abs(values).mean(axis=0)
        baseline = average_precision_score(y, scores)
        rng = np.random.default_rng(SEED)
        orders = [rng.permutation(len(y)) for _ in range(10)]
        totals, features = [], []
        start = 0
        for group, columns in groups.items():
            sl = slice(start, start + len(columns))
            shuffled = x.copy()
            drops = []
            for order in orders:
                shuffled[:, sl] = x[order, sl]
                drops.append(baseline - average_precision_score(y, model.predict_proba(shuffled)[:, pc]))
            total = float(importance[sl].sum())
            totals.append(dict(group=group, n_features=len(columns), sum_mean_abs_shap=total,
                               share_pct=float(100 * total / importance.sum()),
                               ap_drop_mean=float(np.mean(drops)), ap_drop_std=float(np.std(drops))))
            features.extend(dict(feature=name, group=group, mean_abs_shap=float(score))
                            for name, score in zip(columns, importance[sl], strict=True))
            start = sl.stop
    features.sort(key=lambda row: -row["mean_abs_shap"])
    write_csv(report / "feature_importance_top30.csv", features[:30], hashes)
    write_csv(report / "group_importance.csv", totals, hashes)
    # Keep the six signed extremes per object so the error report needs no second fit.
    order = np.argsort(values, axis=1, kind="stable")
    extremes = np.column_stack((order[:, -3:][:, ::-1], order[:, :3]))
    np.savez_compressed(report / "shap_by_phase.npz", **hashes, tce_id=data["tce_id"][test],
                        global_raw=importance[:2001], local_raw=importance[2001:2202],
                        feature_indices=extremes, contributions=np.take_along_axis(values, extremes, axis=1))
    save(report / "explain_summary.json", dict(
        **hashes, policy_sha256=sha(args.results_dir / "frozen_policy.json"),
        test_rows=len(test), n_features=len(names), model=policy["class"], threshold=policy["threshold"],
        max_abs_score_error=delta, matches_within_1e_6=delta <= 1e-6,
        top_15=features[:15], group_share_pct={r["group"]: r["share_pct"] for r in totals},
        shap_output="raw PC log odds", permutation_baseline_ap=float(baseline),
        permutation_repeats=len(orders), permutation_seed=SEED,
        versions={**versions(), "shap": version("shap"), "matplotlib": version("matplotlib")},
    ))


if __name__ == "__main__":
    main()
