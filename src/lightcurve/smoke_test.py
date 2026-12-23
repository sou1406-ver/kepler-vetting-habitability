"""Offline end-to-end check. All data and predictions are synthetic and temporary."""

import csv
import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from astropy.io import fits
from common import read, sha


def fixture(root):
    rng = np.random.default_rng(123)
    for directory in ("data/raw", "data/splits", "stars", "results"):
        (root / directory).mkdir(parents=True)
    base = root / "data/raw/koi.csv"
    ids = np.arange(100000, 100100)
    koi = []
    tces = []
    pred = []
    for star in ids:
        for num, label in enumerate(("PC", "AFP" if star % 2 else "NTP"), 1):
            key = f"{star:09d}_{num:02d}"
            period = 5.0 if num == 1 else 8.0
            if star < 100075:
                koi.append(
                    dict(
                        kepid=star,
                        # A changed ordinal at exactly 1%, and a wrong period at the same ordinal.
                        koi_tce_plnt_num=3 if (star, num) == (100060, 1) else num,
                        koi_period={(100060, 1): 5.05, (100061, 2): 8.081}.get((star, num), period),
                        kepoi_name=key,
                        koi_disposition="CONFIRMED" if num == 1 else "FALSE POSITIVE",
                    )
                )
                if star >= 100060:
                    pred.append(dict(object_id=key, screening_score=float(rng.random())))
            tces.append(
                dict(
                    rowid=f"DR24_{len(tces)}",
                    kepid=star,
                    tce_plnt_num=num,
                    av_training_set=label,
                    tce_period=period,
                    tce_time0bk=1.0,
                    tce_duration=4.0,
                )
            )
    pd.DataFrame(koi).to_csv(base, index=False)
    pd.DataFrame(pred).to_csv(root / "results/kepler_test_predictions.csv", index=False)
    split = dict(
        source_file=base.name,
        source_sha256=sha(base),
        train_indices=list(range(120)),
        test_indices=list(range(120, 150)),
    )
    (root / "data/splits/cv_folds.json").write_text(json.dumps(split))
    p = root / "TCE_DR24.csv"
    pd.DataFrame(tces).to_csv(p, index=False)
    from preprocess import load_catalog

    for k, frame in load_catalog(p).groupby("kepid"):
        fields = {c: np.asarray(frame[c].tolist()) for c in frame if c != "av_training_set"}
        labels = np.asarray(frame.av_training_set.tolist())
        for key, width in [("global_view", 2001), ("local_view", 201)]:
            v = np.zeros((2, width), dtype="float32")
            v[:, width // 2 - 16 : width // 2 + 16] = rng.normal(0, 0.1, (2, 32))
            v[0, width // 2 - 2 : width // 2 + 3] -= 0.4
            v -= np.median(v, axis=1, keepdims=True)
            fields[key] = v / abs(v.min(axis=1, keepdims=True))
            fields[key.replace("view", "count")] = (v != 0).astype("int32")
        fields["transit_depth"] = np.array([400.0, 900.0])
        fields["duration_days"] = fields["tce_duration"] / 24
        np.savez_compressed(
            root / "stars" / f"{k}.npz",
            **fields,
            av_training_set=labels,
            y=(labels == "PC").astype(int),
            excluded="[]",
        )


def offline_shard(root):
    """Replace one cached star via a synthetic FITS response and exercise resume."""
    import preprocess

    k = 100000
    path = root / "stars" / f"{k}.npz"
    path.rename(path.with_suffix(".hold"))
    time = np.arange(0, 20, 0.02)
    flux = 1000 + np.sin(time) + np.random.default_rng(1).normal(0, 0.2, len(time))
    flux[abs((time + 1.5) % 5 - 2.5) < 0.08] -= 4
    primary = fits.PrimaryHDU()
    primary.header["KEPLERID"] = k
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="TIME", format="D", array=time),
            fits.Column(name="PDCSAP_FLUX", format="D", array=flux),
        ]
    )
    table.header["BJDREFI"] = 2454833
    buf = BytesIO()
    fits.HDUList([primary, table]).writeto(buf)
    argv = [
        "--catalog",
        str(root / "TCE_DR24.csv"),
        "--work-dir",
        str(root),
        "--shard",
        "0",
        "--num-shards",
        "4",
    ]
    with (
        patch.object(preprocess, "new_session") as session,
        patch.object(preprocess, "list_urls", return_value=["mock"]),
    ):
        get = session.return_value.__enter__.return_value.get
        get.return_value.content = buf.getvalue()
        preprocess.main(argv)
        preprocess.main(argv)
        get.assert_called_once()
    with np.load(path) as z:
        assert z["global_view"].shape == (2, 2001) and z["local_view"].shape == (2, 201)
        # TCE 1 has a 4/1000 dip. Without transit_depth this information is lost in scaling.
        depth = dict(zip(z["tce_plnt_num"].tolist(), z["transit_depth"].tolist()))
        assert 2500 < depth[1] < 5500, depth


def run(root, step, *args, fail=None):
    cmd = [sys.executable, str(Path(__file__).resolve().with_name(step + ".py")), *args]
    result = subprocess.run(cmd, cwd=root, capture_output=True, text=True, encoding="utf8", errors="replace")
    if fail:
        assert result.returncode and fail in result.stderr, result.stderr
    elif result.returncode:
        raise RuntimeError(result.stdout[-1000:] + result.stderr[-2500:])
    print(step, fail or result.stdout[-400:], flush=True)


def check_unique_koi():
    """A second TCE at the same period must not give one KOI extra weight."""
    from compare_part1 import match_star

    koi = dict(kepoi_name="K00009.01", koi_period="5", koi_tce_plnt_num="1")
    first = dict(tce_id="A", tce_plnt_num=1)
    second = dict(tce_id="B", tce_plnt_num=2)
    periods = {"A": 5.0, "B": 5.0}
    for order in ([second, first], [first, second]):
        pairs, rejected, skipped = match_star(order, periods, [koi])
        assert pairs == [(first, koi, 0.0, "number")]
        assert rejected == 0 and skipped == 1
    koi["koi_tce_plnt_num"] = "3"
    assert not match_star([first, second], periods, [koi])[0]
    assert match_star([second], periods, [koi])[0] == [(second, koi, 0.0, "period")]


def check_spline_recovery():
    """A pydl shape error at one knot spacing must not discard the whole star."""
    import preprocess

    time = np.arange(0, 20, 0.02)
    flux = 1000 + np.sin(time) + np.random.default_rng(2).normal(0, 0.2, len(time))
    original, calls = preprocess.bspline.iterfit, []

    def broken_once(*args, **kwargs):
        calls.append(kwargs["bkspace"])
        if len(calls) == 1:
            raise ValueError("could not broadcast input array from shape (4,61) into shape (4,57)")
        return original(*args, **kwargs)

    with patch.object(preprocess.bspline, "iterfit", broken_once):
        flat = preprocess.flatten([time], [flux])[1]
    assert len(flat) == len(time) and abs(np.median(flat) - 1) < 1e-3


def check_transit_columns():
    """Old NPZ files keep the published 2,242 columns, new ones append three."""
    from explain import feature_groups
    from features import evaluation_array, training_arrays

    rng = np.random.default_rng(3)
    data = dict(global_view=rng.normal(size=(4, 2001)), local_view=rng.normal(size=(4, 201)), y=np.array([0, 1, 0, 1]))
    index = np.arange(4)
    old = evaluation_array(data, index)
    assert old.shape == (4, 2242)
    try:
        evaluation_array(data, index, True)
    except ValueError:
        pass
    else:
        raise AssertionError("Missing transit_depth must be rejected")
    data.update(transit_depth=np.full(4, 100.0), tce_period=np.full(4, 10.0), tce_duration=np.full(4, 1.0))
    new = evaluation_array(data, index, True)
    np.testing.assert_array_equal(new[:, :2242], old)
    np.testing.assert_allclose(new[:, 2242:], [[2, 1, 0]] * 4)
    x, _ = training_arrays(data, index, True)
    assert x.shape == (8, 2245) == (8, sum(map(len, feature_groups(True).values())))
    np.testing.assert_array_equal(x[:4, 2242:], x[4:, 2242:])


def main():
    check_unique_koi()
    check_spline_recovery()
    check_transit_columns()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        fixture(root)
        offline_shard(root)
        out = root / "results/lightcurve"
        data = ["--npz", "views.npz"]
        merge = ["--catalog", "TCE_DR24.csv", "--work-dir", ".", *data]
        star = root / "stars/100001.npz"
        star.rename(star.with_suffix(".hold"))
        run(root, "merge", *merge, fail="Missing 1 stars")
        run(root, "merge", *merge, "--allow-missing")
        assert read(out / "pilot_manifest.json")["missing_stars"] == [100001]
        assert not (root / "views.npz").exists()
        star.with_suffix(".hold").rename(star)
        run(root, "merge", *merge)
        with np.load(root / "views.npz") as views:
            np.testing.assert_array_equal(views["tce_period"], np.where(views["tce_plnt_num"] == 1, 5.0, 8.0))
        run(root, "make_split", *data)
        run(root, "make_split", *data, fail="FileExistsError")
        split = read(root / "data/splits/lightcurve_split.json")
        assert set(range(100060, 100075)) <= set(split["stars"]["test"])
        assert not set(range(100000, 100060)) & set(split["stars"]["test"])
        assert sum(v["tce"] for v in split["counts"].values()) == 200
        with (root / "other.npz").open("wb") as f:
            f.write(b"wrong data")
        run(root, "select_model", "--npz", "other.npz", fail="Split does not match")
        run(root, "select_model", *data, "--time-budget", "8", "--n-jobs", "2")
        run(root, "select_model", *data, fail="FileExistsError")
        assert read(out / "frozen_policy.json")["transit_features"] is True
        run(root, "evaluate_test", *data)
        run(root, "evaluate_test", *data, fail="FileExistsError")
        run(root, "compare_part1", *data)
        run(root, "compare_part1", *data, fail="FileExistsError")
        comparison = read(out / "compare_part1.json")
        assert comparison["n"] == comparison["distinct_koi"] == 29
        assert comparison["false_positive_fraction"] == 14 / 29
        assert comparison["matched_by_number"] == 28
        assert comparison["matched_by_period"] == comparison["rejected_period_mismatch"] == 1
        with (out / "compare_part1.csv").open(encoding="utf8") as f:
            pairs = {r["kepoi_name"]: r for r in csv.DictReader(f)}
        assert len(pairs) == 29 and "000100061_02" not in pairs
        recovered = pairs["000100060_01"]
        assert recovered["match_by"] == "period" and recovered["koi_tce_plnt_num"] == "3"
        assert recovered["tce_plnt_num"] == "1" and float(recovered["relative_period_error"]) == 0.01
        assert all(float(r["relative_period_error"]) <= 0.01 for r in pairs.values())
        assert read(out / "test_metrics.json")["bootstrap"]["valid"] == 1000
        for path in out.iterdir():
            if path.name == "pilot_manifest.json":
                assert read(path)["npz_sha256"] == sha(root / "astronet_pilot.npz")
                continue
            digest = sha(root / "views.npz")
            if path.suffix == ".csv":
                with path.open(encoding="utf8") as f:
                    rows = list(csv.DictReader(f))
                    assert rows and all(r["npz_sha256"] == digest for r in rows)
            else:
                assert read(path)["npz_sha256"] == digest
        print("PASS: synthetic data only")


if __name__ == "__main__":
    main()
