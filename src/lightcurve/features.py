"""AutoML inputs: two normalized views and, for newer NPZ files, three transit measurements."""

import json

import numpy as np


TRANSIT = ("transit_depth", "tce_period", "tce_duration")


def make_features(global_view, local_view, transit=None):
    g = np.asarray(global_view, dtype=np.float32)
    l = np.asarray(local_view, dtype=np.float32)
    parts = [g, l]
    for v in (g, l):
        d = np.diff(v, axis=1)
        parts.append(np.quantile(v, [0.01, 0.05, 0.1, 0.25, 0.75, 0.9, 0.95, 0.99], axis=1).T)
        parts.append(
            np.column_stack(
                [
                    v.mean(1),
                    v.std(1),
                    np.abs(d).mean(1),
                    d.std(1),
                    np.abs(v - v[:, ::-1]).mean(1),
                    (v < -0.5).mean(1),
                    (v < -0.1).mean(1),
                ]
            )
        )
    for w in (3, 7, 15, 31, 61):
        c = l[:, 100 - w // 2 : 101 + w // 2]
        parts.append(np.column_stack([c.mean(1), c.min(1)]))
    if transit is not None:
        # Last, so the 2,242 view columns keep the positions used by the published model.
        parts.append(np.log10(transit))
    x = np.ascontiguousarray(np.concatenate(parts, axis=1), dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Đặc trưng bị NaN/Inf.")
    return x


def load_data(path):
    keys = [
        "global_view",
        "local_view",
        "y",
        "kepid",
        "tce_id",
        "av_training_set",
        "tce_plnt_num",
        "tce_period",
    ]
    with np.load(path, allow_pickle=False) as f:
        missing = set(keys) - set(f.files)
        if missing:
            raise ValueError(f"NPZ thiếu các trường: {sorted(missing)}")
        # The published NPZ predates transit_depth. It still loads, with the views only.
        extra = [k for k in TRANSIT if k not in keys] if "transit_depth" in f.files else []
        data = {k: f[k] for k in keys + extra}
        manifest = json.loads(str(f["manifest"].item())) if "manifest" in f.files else {}
    if manifest.get("is_complete") is False:
        raise ValueError("Dữ liệu chưa hoàn tất (is_complete=False).")
    n = len(data["y"])
    periods = data["tce_period"]
    if periods.shape != (n,) or not np.isfinite(periods).all() or np.any(periods <= 0):
        raise ValueError("Expected one finite positive tce_period per TCE")
    for k in extra:
        if data[k].shape != (n,) or not np.isfinite(data[k]).all() or np.any(data[k] <= 0):
            raise ValueError(f"Expected one finite positive {k} per TCE")
    labels = data["av_training_set"].astype(str)
    if data["global_view"].shape != (n, 2001) or data["local_view"].shape != (n, 201):
        raise ValueError("global_view phải (N,2001), local_view phải (N,201).")
    if not (np.isfinite(data["global_view"]).all() and np.isfinite(data["local_view"]).all()):
        raise ValueError("View có NaN/Inf.")
    if not np.array_equal(data["y"], (labels == "PC").astype(int)):
        raise ValueError("Nhãn không khớp: PC=1, AFP/NTP=0.")
    if len(np.unique(data["tce_id"])) != n:
        raise ValueError("Trùng tce_id.")

    if not set(labels) <= {"PC", "AFP", "NTP"} or not n:
        raise ValueError("Invalid TCE labels")
    ids = [f"{int(k):09d}_{int(p):02d}" for k, p in zip(data["kepid"], data["tce_plnt_num"])]
    if not np.array_equal(ids, data["tce_id"]):
        raise ValueError("TCE identifiers disagree with kepid or tce_plnt_num")
    return data


def has_transit(data):
    return "transit_depth" in data


def transit_values(data, idx, enabled):
    if not enabled:
        return None
    if not has_transit(data):
        raise ValueError("This policy needs an NPZ with transit_depth")
    return np.column_stack([data[k][idx] for k in TRANSIT])


def evaluation_array(data, idx, transit=False):
    return make_features(data["global_view"][idx], data["local_view"][idx], transit_values(data, idx, transit))


def training_arrays(data, idx, transit=False):
    # Mirror after splitting so the reversed views never enter validation/test.
    g, l = data["global_view"][idx], data["local_view"][idx]
    t = transit_values(data, idx, transit)
    return (
        np.concatenate([make_features(g, l, t), make_features(g[:, ::-1], l[:, ::-1], t)]),
        np.tile(data["y"][idx], 2),
    )
