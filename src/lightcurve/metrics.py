"""PC metrics and cluster bootstrap, sampling entire stars."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_metrics(y, probability, threshold=0.5):
    pred = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(
        accuracy=float(accuracy_score(y, pred)),
        balanced_accuracy=float(balanced_accuracy_score(y, pred)),
        mcc=float(matthews_corrcoef(y, pred)),
        specificity=float(tn / (tn + fp)) if tn + fp else 0.0,
        brier=float(brier_score_loss(y, probability)),
        roc_auc=float(roc_auc_score(y, probability)),
        average_precision=float(average_precision_score(y, probability)),
        precision=float(precision_score(y, pred, zero_division=0)),
        recall=float(recall_score(y, pred, zero_division=0)),
        f1=float(f1_score(y, pred, zero_division=0)),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        threshold=threshold,
    )


def select_f1_threshold(y, probability):
    precision, recall, thresholds = precision_recall_curve(y, probability)
    den = precision[:-1] + recall[:-1]
    scores = np.divide(2 * precision[:-1] * recall[:-1], den, out=np.zeros_like(den), where=den > 0)
    # Thêm ngưỡng 0,5 để ưu tiên giữ mặc định nếu F1 đã tối ưu.
    thresholds = np.append(thresholds, 0.5)
    scores = np.append(scores, f1_score(y, probability >= 0.5, zero_division=0))
    tied = np.flatnonzero(np.isclose(scores, scores.max(), rtol=0, atol=1e-12))
    # Bằng F1: chọn gần 0,5 nhất; vẫn bằng: threshold lớn hơn.
    best = min(tied, key=lambda i: (abs(float(thresholds[i]) - 0.5), -float(thresholds[i])))
    return float(thresholds[best])


def intervals(y, stars, scorer, seed=123, repeats=1000):
    """Resample stars with replacement and keep every TCE from each selected star."""
    unique, group = np.unique(stars, return_inverse=True)
    members = [np.flatnonzero(group == i) for i in range(len(unique))]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(repeats):
        idx = np.concatenate([members[i] for i in rng.integers(len(unique), size=len(unique))])
        if np.unique(y[idx]).size == 2:
            draws.append(scorer(idx))
    if not draws:
        raise ValueError("No two-class bootstrap samples")
    return dict(
        unit="kepid",
        seed=seed,
        requested=repeats,
        valid=len(draws),
        ci95={key: np.percentile([row[key] for row in draws], [2.5, 97.5]).tolist() for key in draws[0]},
    )
