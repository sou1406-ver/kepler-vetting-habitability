"""One-shot PC evaluation. An interrupted scoring attempt remains locked."""

import numpy as np
from common import SEED, load_run, parser, read, save, sha, versions, write_csv
from features import evaluation_array, training_arrays
from metrics import binary_metrics, intervals
from threadpoolctl import threadpool_limits


def main(argv=None, checkpoint=None):
    args = parser(__doc__).parse_args(argv)
    out = args.results_dir
    report = out / "test_metrics.json"
    predictions = out / "test_predictions.csv"
    for path in (report, predictions):
        if path.exists():
            raise FileExistsError(path)
    policy_path = out / "frozen_policy.json"
    policy = read(policy_path)
    data, idx, hashes = load_run(args)
    if any(policy[k] != v for k, v in hashes.items()) or policy["versions"] != versions():
        raise ValueError("Environment, NPZ or split differs from the frozen run")
    from learners import restore

    test = idx["test"]
    threshold = policy["threshold"]
    transit = policy.get("transit_features", False)
    with threadpool_limits(limits=policy["n_jobs"]):
        # FLAML used retrain_full=False. Validation was used only for selection.
        model = restore(policy).fit(*training_arrays(data, idx["train"], transit))
        info = {**hashes, "policy_sha256": sha(policy_path), "positive": "PC", "refit": "train only"}
        save(report, dict(info, state="started"))
        if checkpoint:
            checkpoint()
        x = evaluation_array(data, test, transit)
        prob = model.predict_proba(x)[:, list(model.classes_).index(1)]
    y = data["y"][test]
    stars = data["kepid"][test]
    metrics = binary_metrics(y, prob, threshold)
    rows = [
        dict(
            tce_id=data["tce_id"][i],
            kepid=int(data["kepid"][i]),
            tce_plnt_num=int(data["tce_plnt_num"][i]),
            av_training_set=data["av_training_set"][i],
            y_true=int(data["y"][i]),
            p_planet=float(score),
        )
        for i, score in zip(test, prob)
    ]
    write_csv(predictions, rows, hashes)

    def score(ix):
        draw = binary_metrics(y[ix], prob[ix], threshold)
        return {k: v for k, v in draw.items() if k != "threshold"}

    ci = intervals(y, stars, score, seed=SEED)
    cm = [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
    result = dict(
        info,
        **metrics,
        state="complete",
        n=len(test),
        stars=int(np.unique(stars).size),
        confusion_matrix=cm,
        labels=[0, 1],
        bootstrap=ci,
        predictions_sha256=sha(predictions),
    )
    tmp = report.with_suffix(".part")
    save(tmp, result)
    tmp.replace(report)
    print(metrics)


if __name__ == "__main__":
    main()
