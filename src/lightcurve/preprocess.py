"""AstroNet views from tungphan.ipynb. Each star is an atomic resume unit."""

import argparse
import json
import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from pydl.pydlutils import bspline
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

MAST = "https://archive.stsci.edu/missions/kepler/lightcurves/"
FITS_RE = re.compile(r"kplr(\d{9})-\d+_llc\.fits", re.I)
COLS = [
    "rowid",
    "kepid",
    "tce_plnt_num",
    "tce_id",
    "av_training_set",
    "tce_period",
    "tce_time0bk",
    "tce_duration",
    "split_order",
]


class SplineError(Exception):
    pass


class InsufficientPointsError(Exception):
    pass


def robust_mask(y, cut):
    """Mặt nạ loại outlier (robust_mean gốc của AstroNet, chỉ giữ phần mask)."""
    absdev = np.abs(y - np.median(y))
    sigma = 1.4826 * np.median(absdev)
    if sigma < 1e-24:
        sigma = 1.253 * np.mean(absdev)
    sc = max(cut, 1.0)
    corr = (-0.15405 + 0.90723 * sc - 0.23584 * sc**2 + 0.020142 * sc**3) if sc <= 4.5 else 1.0
    sigma = np.std(y[absdev <= cut * sigma]) / corr
    return absdev <= cut * sigma


def kepler_spline(time, flux, bkspace, maxiter=5, cut=3):
    """Spline bậc ba cho một đoạn light curve, lặp loại outlier."""
    if len(time) < 4:
        raise InsufficientPointsError
    t0, span = time.min(), time.max() - time.min()
    time, bkspace = (time - t0) / span, bkspace / span
    spline = mask = None
    for _ in range(maxiter):
        if spline is None:
            mask = np.ones_like(time, dtype=bool)
        else:
            new = robust_mask(flux - spline, cut)
            if np.all(new == mask):
                break
            mask = new
        if mask.sum() < 4:
            raise InsufficientPointsError
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                curve = bspline.iterfit(time[mask], flux[mask], bkspace=bkspace)[0]
            spline = curve.value(time)[0]
        except (IndexError, TypeError, ValueError) as e:
            # pydl raises ValueError when a rejected knot changes the coefficient shape.
            # Skip this knot spacing only, the other spacings can still fit the star.
            raise SplineError(str(e))
    return spline, mask


def fit_spline(times, fluxes, bk_min=0.5, bk_max=20.0, bk_num=20, maxiter=5):
    """Chọn khoảng knot theo BIC trên toàn bộ các đoạn; NaN nếu thất bại."""
    failed = [np.full(len(f), np.nan) for f in fluxes]
    diffs = np.concatenate([np.diff(f) / np.sqrt(2) for f in fluxes])
    if not diffs.size:
        return failed
    sigma = np.median(np.abs(diffs)) * 1.48
    best, best_bic = None, None
    for bk in np.logspace(np.log10(bk_min), np.log10(bk_max), bk_num):
        nparams = npoints = ssr = 0
        pieces, bad = [], False
        for t, f in zip(times, fluxes):
            try:
                s, m = kepler_spline(t, f, bk, maxiter)
            except InsufficientPointsError:
                pieces.append(np.full(len(f), np.nan))
                continue
            except SplineError:
                bad = True
                break
            pieces.append(s)
            nparams += int((t.max() - t.min()) / bk) + 1 + 3 - 1
            npoints += m.sum()
            ssr += np.sum((f[m] - s[m]) ** 2)
        if bad or not npoints:
            continue
        bic = npoints * np.log(2 * np.pi * sigma**2) + ssr / sigma**2 + nparams * np.log(npoints)
        if best is None or bic < best_bic:
            best, best_bic = pieces, bic
    return failed if best is None else best


def bin_median(x, y, num_bins, bin_width, x_min, x_max):
    """Median binning (x đã sắp xếp tăng dần). Trả về (giá trị bin, số điểm mỗi bin)."""
    if len(x) < 2 or x_min >= x_max or x_min > x[-1] or not 0 < bin_width < x_max - x_min:
        raise ValueError("Tham số binning không hợp lệ")
    step = (x_max - x_min - bin_width) / (num_bins - 1)
    out, cnt = np.zeros(num_bins), np.zeros(num_bins, dtype=int)
    lo, hi = x_min, x_min + bin_width
    for i in range(num_bins):
        a, b = np.searchsorted(x, [lo, hi])
        if b > a:
            out[i], cnt[i] = np.median(y[a:b]), b - a
        lo += step
        hi += step
    return out, cnt


def load_catalog(path, seed=123):
    """Giữ PC/AFP/NTP, giữ thứ tự của notebook. make_split.py chia tập riêng."""
    raw = pd.read_csv(path, comment="#", float_precision="round_trip")
    lab = raw.av_training_set.astype("string").str.strip().str.upper()
    df = raw.loc[
        lab.isin(["PC", "AFP", "NTP"]),
        ["rowid", "kepid", "tce_plnt_num", "tce_period", "tce_time0bk", "tce_duration"],
    ].copy()
    df["av_training_set"] = lab[df.index]
    # NASA TAP can return alphanumeric row IDs. They are metadata, not features.
    df = df.astype({"rowid": str, "kepid": "int64", "tce_plnt_num": "int64"})
    df["tce_id"] = [f"{k:09d}_{n:02d}" for k, n in zip(df.kepid, df.tce_plnt_num)]

    stars = np.sort(df.kepid.unique())
    stars = stars[np.random.RandomState(seed).permutation(len(stars))]
    n = len(stars)

    star_rank = pd.Series(np.arange(n), index=stars)

    df["_rank"] = df.kepid.map(star_rank)
    df = df.sort_values(["_rank", "tce_plnt_num"]).reset_index(drop=True)
    df["split_order"] = np.arange(len(df))
    if df.empty or df.tce_id.duplicated().any():
        raise ValueError("Empty or duplicate TCE IDs")
    return df[COLS]


def new_session():
    s = requests.Session()
    s.mount(
        "https://",
        HTTPAdapter(
            max_retries=Retry(
                total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"]
            )
        ),
    )
    return s


def list_urls(s, kepid):
    p = f"{kepid:09d}"
    r = s.get(f"{MAST}{p[:4]}/{p}/", timeout=(15, 90))
    if r.status_code == 404:
        return []
    r.raise_for_status()
    urls = {urljoin(r.url, h) for h in re.findall(r'href=["\']([^"\']+)["\']', r.text, re.I)}
    return sorted(u for u in urls if (m := FITS_RE.fullmatch(u.rsplit("/", 1)[-1])) and int(m[1]) == kepid)


def read_fits(payload, kepid):
    """TIME (BKJD) và PDCSAP_FLUX hữu hạn, đã sắp xếp và bỏ timestamp trùng."""
    with fits.open(BytesIO(payload), memmap=False) as h:
        if int(h[0].header.get("KEPLERID", -1)) != kepid:
            raise ValueError("KEPLERID không khớp")
        hdr = h[1].header
        if "BJDREFI" not in hdr:
            raise ValueError("Thiếu mốc thời gian BJD")
        off = float(hdr["BJDREFI"]) + float(hdr.get("BJDREFF", 0)) - 2454833.0
        t = np.asarray(h[1].data["TIME"], dtype=np.float64) + off
        f = np.asarray(h[1].data["PDCSAP_FLUX"], dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok]
    o = np.argsort(t)
    t, f = t[o], f[o]
    keep = np.r_[True, np.diff(t) > 0] if len(t) else np.array([], dtype=bool)
    return t[keep], f[keep]


def flatten(all_t, all_f, gap=0.75):
    """Tách đoạn theo gap > 0,75 ngày, fit spline BIC rồi chia flux cho spline."""
    ts, fs = [], []
    for t, f in zip(all_t, all_f):
        edges = np.r_[0, np.flatnonzero(np.diff(t) > gap) + 1, len(t)]
        for a, b in zip(edges[:-1], edges[1:]):
            ts.append(t[a:b])
            fs.append(f[a:b])
    if not ts:
        raise ValueError("Không có điểm hữu hạn")
    d = np.concatenate([np.diff(f) for f in fs])
    if not len(d) or np.median(np.abs(d)) == 0:
        raise ValueError("Light curve suy biến")
    base = np.concatenate(fit_spline(ts, fs))
    t, f = np.concatenate(ts), np.concatenate(fs)
    ok = np.isfinite(base) & (base != 0)
    flat = f[ok] / base[ok]
    if len(flat) < 2 or not np.isfinite(flat).all():
        raise ValueError("Spline thất bại")
    return t[ok], flat


def one_view(phase, flux, n, lo, hi, width):
    v, c = bin_median(phase, flux, n, width, lo, hi)
    v = np.where(c > 0, v, np.median(flux))
    v = v - np.median(v)
    scale = abs(v.min())
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("View phẳng")
    return (v / scale).astype(np.float32), c.astype(np.int32), float(scale)


def make_views(t, flat, row):
    dur, per = row.tce_duration / 24.0, row.tce_period
    phase = np.mod(t + (per / 2 - row.tce_time0bk), per) - per / 2
    o = np.argsort(phase)
    phase, flat = phase[o], flat[o]
    gv, gc, _ = one_view(phase, flat, 2001, -per / 2, per / 2, per / 2001)
    half = min(per / 2, 4.0 * dur)
    lv, lc, depth = one_view(phase, flat, 201, -half, half, 0.16 * dur)
    # Scaling by the deepest bin removes the depth from both views, so keep it in ppm.
    return dict(global_view=gv, local_view=lv, global_count=gc, local_count=lc, transit_depth=1e6 * depth)


def process_star(kepid, rows, stars_dir):
    """Xử lý một sao và ghi stars/<kepid>.npz (ghi xong mới coi là hoàn tất)."""
    records, excluded, valid = [], [], []
    for r in rows.itertuples():
        if (
            not np.isfinite([r.tce_period, r.tce_time0bk, r.tce_duration]).all()
            or r.tce_period <= 0
            or r.tce_duration <= 0
            or r.tce_duration / 24 >= r.tce_period
        ):
            excluded.append((r.tce_id, "Period/epoch/duration không hợp lệ"))
        else:
            valid.append(r)
    if valid:
        with new_session() as s:
            urls = list_urls(s, kepid)
            ts, fs = [], []
            for u in urls:
                resp = s.get(u, timeout=(15, 120))
                resp.raise_for_status()
                if not resp.content.startswith(b"SIMPLE  "):
                    raise ValueError(f"Không phải FITS: {u}")
                t, f = read_fits(resp.content, kepid)
                if len(t):
                    ts.append(t)
                    fs.append(f)
        try:
            if not urls:
                raise ValueError("no_fits")
            t, flat = flatten(ts, fs)
            t, i = np.unique(t, return_index=True)
            flat = flat[i]
        except ValueError as e:
            excluded += [(r.tce_id, str(e)) for r in valid]
            valid = []
        for r in valid:
            try:
                rec = make_views(t, flat, r)
                rec.update(
                    {k: getattr(r, k) for k in COLS},
                    y=int(r.av_training_set == "PC"),
                    duration_days=r.tce_duration / 24.0,
                )
                records.append(rec)
            except ValueError as e:
                excluded.append((r.tce_id, str(e)))
    arrays = {k: np.asarray([x[k] for x in records]) for k in records[0]} if records else {}
    tmp = stars_dir / f"{kepid}.tmp.npz"
    np.savez_compressed(tmp, excluded=np.array(json.dumps(excluded)), **arrays)
    tmp.replace(stars_dir / f"{kepid}.npz")


def run_shard(catalog, out, shard, num_shards, workers, checkpoint=None):
    """Chỉ xử lý các sao của shard; ghi stars/<kepid>.npz. Việc gộp làm ở notebook merge."""
    stars_dir = out / "stars"
    stars_dir.mkdir(parents=True, exist_ok=True)
    if not 0 <= shard < num_shards:
        raise ValueError("Expected 0 <= shard < num_shards")
    groups = {int(k): g for k, g in catalog.groupby("kepid")}
    mine = [k for i, k in enumerate(sorted(groups)) if i % num_shards == shard]
    pending = [k for k in mine if not (stars_dir / f"{k}.npz").exists()]
    todo = pending
    print(
        f"Shard {shard}/{num_shards}: {len(mine)} sao; đã xong {len(mine) - len(pending)}; lần này xử lý {len(todo)}"
    )

    def safe(k):
        try:
            process_star(k, groups[k], stars_dir)
            return k, None
        except Exception as e:
            return k, f"{type(e).__name__}: {e}"

    t0, errors = time.time(), {}
    with ThreadPoolExecutor(workers) as pool:
        for n, (k, err) in enumerate(pool.map(safe, todo), 1):
            if err:
                errors[k] = err
                print("Lỗi", k, err[:150])
            if n % 10 == 0 or n == len(todo):
                if checkpoint:
                    checkpoint()
                print(f"{n}/{len(todo)} sao, {(time.time() - t0) / 60:.1f} phút", flush=True)

    exclusions = []
    for k in mine:
        path = stars_dir / f"{k}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as part:
                exclusions.extend((k, *item) for item in json.loads(part["excluded"].item()))
    pd.DataFrame(exclusions, columns=["kepid", "tce_id", "reason"]).to_csv(
        out / f"excluded_shard{shard:02d}.csv", index=False
    )
    pd.Series(errors, name="error").rename_axis("kepid").to_csv(out / f"download_errors_shard{shard:02d}.csv")
    left = [k for k in mine if not (stars_dir / f"{k}.npz").exists()]
    print(f"Xong shard {shard}: còn {len(left)} sao chưa có file; lỗi lần này {len(errors)}")
    if not left:
        print("SHARD HOÀN TẤT.")
    return left


def main(argv=None, checkpoint=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    left = run_shard(
        load_catalog(args.catalog), args.work_dir, args.shard, args.num_shards, args.workers, checkpoint
    )
    if left:
        raise RuntimeError(f"{len(left)} failed stars in shard {args.shard}. Retry to resume.")


if __name__ == "__main__":
    main()
