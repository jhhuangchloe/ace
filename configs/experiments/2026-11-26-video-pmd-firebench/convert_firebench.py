"""Convert the downloaded FireBench AGL planes into paired fine (1 m) / coarse (4 m)
zarr stores that the PMD video data loader reads directly.

Input: the raw per-case stores written by
``../2026-10-15-video-pmd-two-block-v3-baseline/download_firebench.py``
(``/data/pmd/firebench/agl_v2024.04/u{N}/ramp{S}.zarr``, dims ``(zag, t, x, y)``).

Output: one fine and one coarse store per split, cases stacked along a ``case`` dim so
the training config can read them with ``XarrayEnsembleDataConfig`` (each case becomes
its own dataset, so no 9-frame clip spans two fires):

    /data/pmd/firebench/pmd_v1/{train,val,test}_{fine,coarse}.zarr
    dims (time, case, latitude, longitude); float32; 5 channels
    (time first: the async zarr reader in fme/core/dataset/utils.py slices axis 0 as time)

Mapping onto the PMD grid conventions (see blastnet_dataset_recommendation.md in the
2026-10-15 experiment folder):
- latitude  <- x, streamwise (1528 m, inflow/outflow; the model zero-pads H)
- longitude <- y, lateral (252 m, periodic; the model wraps W)
- pseudo-degrees: 0.001 deg per 1 m cell, centred on the equator, so cos(lat) area
  weights are 1 to within 1e-4 and the calendar embedding's longitude shift is < 61 s
- time: the true 1 s frame spacing (t = 250..400 s after the start of the run) on
  2000-01-01, so the calendar features are effectively constant
- coarse = exact 4x4 box mean of the fine physical values (``twoblock.D``)

Channels:
    u_10m, v_10m        streamwise / lateral wind 10 m above ground       [m/s]
    theta_10m           potential temperature 10 m above ground           [K]
    fire_temp_excess    max(T_s - 283.15 K, 0), solid fuel temperature at
                        the ground; intermittent and heavy-tailed, so the
                        model config log1p-transforms it like PRATEsfc     [K]
    theta_1p5m          potential temperature 1.5 m above ground          [K]

Every case is truncated to its first 151 frames (t = 250..400 s): 110 of the 117
cases have exactly that many; the 7 long cases (551 frames) keep their extra 400
frames in the raw store for later use.

Split by wind folder (never by time within a fire): u10 -> val, u18 -> test, the
other 7 wind speeds -> train; all 13 slopes in each.

Resumable: converted case ids are recorded in each store's ``converted.json``, and
cases whose raw store has not finished downloading are skipped (re-run later).

    python -I convert_firebench.py                 # convert whatever is downloaded
    python -I convert_firebench.py --status        # show progress per split
    python -I convert_firebench.py --stats         # convert, then write norm_stats.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import zarr
from numcodecs import Blosc

RAW = "/data/pmd/firebench/agl_v2024.04"
OUT = "/data/pmd/firebench/pmd_v1"
WINDS = [6, 8, 10, 12, 14, 16, 18, 20, 22]
SLOPES = [0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5, 25, 27.5, 30]
SPLITS = {
    "train": [w for w in WINDS if w not in (10, 18)],
    "val": [10],
    "test": [18],
}
N_T = 151
NX, NY = 1528, 252
FACTOR = 4
DEG_PER_M = 0.001
T_REF = 283.15
T_CHUNK = 16
T_UNITS = {"milliseconds": 1e3, "nanoseconds": 1e9}  # raw t units -> per second
CHANNELS = {
    # name: (raw variable, height above ground [m], long_name, units)
    "u_10m": ("u", 10.0, "streamwise wind 10 m above ground", "m/s"),
    "v_10m": ("v", 10.0, "lateral wind 10 m above ground", "m/s"),
    "theta_10m": ("theta", 10.0, "potential temperature 10 m above ground", "K"),
    "fire_temp_excess": ("T_s", 0.0, f"max(T_s - {T_REF} K, 0) at the ground", "K"),
    "theta_1p5m": ("theta", 1.5, "potential temperature 1.5 m above ground", "K"),
}
COMPRESSOR = Blosc(cname="zstd", clevel=3, shuffle=Blosc.SHUFFLE)


def _slope_str(s: float) -> str:
    return str(int(s)) if float(s).is_integer() else str(s)


def split_cases(split: str) -> list[str]:
    return [f"u{w}/ramp{_slope_str(s)}" for w in SPLITS[split] for s in SLOPES]


def fine_coords() -> tuple[np.ndarray, np.ndarray]:
    lat = ((np.arange(NX) - (NX - 1) / 2) * DEG_PER_M).astype(np.float64)
    lon = ((np.arange(NY) + 0.5) * DEG_PER_M).astype(np.float64)
    return lat, lon


def coarsen(a: np.ndarray) -> np.ndarray:
    """Exact 4x4 box mean over the last two dims (``twoblock.conservative_downsample``)."""
    *lead, h, w = a.shape
    return a.reshape(*lead, h // FACTOR, FACTOR, w // FACTOR, FACTOR).mean(axis=(-3, -1))


def _create_store(path: str, split: str, coarse: bool) -> zarr.Group:
    cases = split_cases(split)
    lat, lon = fine_coords()
    if coarse:  # coarse cell centres = means of their 4 fine centres
        lat = lat.reshape(-1, FACTOR).mean(axis=1)
        lon = lon.reshape(-1, FACTOR).mean(axis=1)
    g = zarr.open_group(path, mode="w", zarr_format=2)
    g.attrs.update(
        {
            "title": f"FireBench AGL planes for PMD ({split}, "
            f"{'coarse 4 m' if coarse else 'fine 1 m'})",
            "source": "gs://firebench/agl/v2024.04 (Wang et al., arXiv:2406.08589)",
            "converted_by": "configs/experiments/2026-11-26-video-pmd-firebench/"
            "convert_firebench.py",
            "grid_mapping": "latitude <- streamwise x, longitude <- lateral y "
            f"(periodic); {DEG_PER_M} pseudo-degrees per metre",
        }
    )

    def coord(name, values, dims, attrs, dtype):
        a = g.create_array(name, shape=values.shape, dtype=dtype, chunks=values.shape,
                           compressors=COMPRESSOR, fill_value=None)
        a[:] = values
        a.attrs.update({"_ARRAY_DIMENSIONS": dims, **attrs})

    coord("case", np.array(cases, dtype="<U16"), ["case"], {}, "<U16")
    coord("time", (250 + np.arange(N_T)).astype(np.int64), ["time"],
          {"units": "seconds since 2000-01-01 00:00:00", "calendar": "julian"}, np.int64)
    coord("latitude", lat, ["latitude"], {"units": "degrees_north"}, np.float64)
    coord("longitude", lon, ["longitude"], {"units": "degrees_east"}, np.float64)
    shape = (N_T, len(cases), len(lat), len(lon))
    for name, (_, _, long_name, units) in CHANNELS.items():
        a = g.create_array(name, shape=shape, dtype=np.float32,
                           chunks=(T_CHUNK, 1, len(lat), len(lon)),
                           compressors=COMPRESSOR, fill_value=np.nan)
        a.attrs.update({"_ARRAY_DIMENSIONS": ["time", "case", "latitude", "longitude"],
                        "long_name": long_name, "units": units})
    zarr.consolidate_metadata(path, zarr_format=2)
    return g


def _done_path(store: str) -> str:
    return os.path.join(store, "converted.json")


def _read_done(store: str) -> dict:
    p = _done_path(store)
    return json.load(open(p)) if os.path.exists(p) else {}


def _write_done(store: str, done: dict) -> None:
    tmp = _done_path(store) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(done, f, indent=1, sort_keys=True)
    os.replace(tmp, _done_path(store))


def read_case(case: str) -> dict[str, np.ndarray]:
    """Physical fine fields, (N_T, NX, NY) float32 each."""
    g = zarr.open_group(os.path.join(RAW, case + ".zarr"), mode="r", zarr_format=2)
    zag = [float(z) for z in g["zag"][:]]
    # Most cases store t in milliseconds (250002, 251002, ...), but four of the long
    # cases store it in nanoseconds (250002500000, ...); all are 1 s frames from ~250 s.
    units = g["t"].attrs.get("units")
    if units not in T_UNITS:
        raise ValueError(f"{case}: unknown time units {units!r}")
    t = g["t"][:] / T_UNITS[units]  # seconds
    if (len(t) < N_T or not np.allclose(np.diff(t[:N_T]), 1.0, atol=1e-6)
            or abs(t[0] - 250.0) > 0.01):
        raise ValueError(f"{case}: unexpected time axis {t[:3]} s ... (n={len(t)})")
    out = {}
    for name, (var, height, _, _) in CHANNELS.items():
        a = np.asarray(g[var][zag.index(height), :N_T], dtype=np.float32)
        if a.shape != (N_T, NX, NY):
            raise ValueError(f"{case}: {var} has shape {a.shape}")
        if var == "T_s":
            a = np.maximum(a - T_REF, 0.0)
        if not np.isfinite(a).all():
            raise ValueError(f"{case}: non-finite values in {var}")
        out[name] = a
    return out


def convert(split: str) -> None:
    cases = split_cases(split)
    stores = {res: os.path.join(OUT, f"{split}_{res}.zarr") for res in ("fine", "coarse")}
    for res, path in stores.items():
        if not os.path.exists(path):
            _create_store(path, split, coarse=(res == "coarse"))
    done = _read_done(stores["fine"])
    for i, case in enumerate(cases):
        if case in done:
            continue
        if not os.path.exists(os.path.join(RAW, case + ".zarr")):
            continue  # still downloading
        t0 = time.time()
        fields = read_case(case)
        stats = {}
        for res, path in stores.items():
            g = zarr.open_group(path, mode="r+", zarr_format=2)
            for name, a in fields.items():
                g[name][:, i] = coarsen(a) if res == "coarse" else a
        for name, a in fields.items():
            stats[name] = [float(a.min()), float(a.mean()), float(a.max())]
        done[case] = {"index": i, "min_mean_max": stats}
        _write_done(stores["fine"], done)
        _write_done(stores["coarse"], done)
        print(f"{split} [{len(done)}/{len(cases)}] {case} -> case {i} "
              f"({time.time() - t0:.0f} s)", flush=True)


def status() -> None:
    for split in SPLITS:
        path = os.path.join(OUT, f"{split}_fine.zarr")
        done = _read_done(path) if os.path.exists(path) else {}
        missing = [c for c in split_cases(split) if c not in done]
        print(f"{split}: {len(done)}/{len(split_cases(split))} converted; "
              f"missing: {missing if len(missing) <= 6 else str(len(missing)) + ' cases'}")


LOG_SCALES = {"fire_temp_excess": 1.0}  # must match log_transform_channels in the config


def norm_stats(frame_step: int = 5) -> dict:
    """Train-split per-channel mean/std of the fine and coarse stores, in the model's
    space (log1p(x * scale) for LOG_SCALES channels), over every ``frame_step``-th frame
    of every converted case. Written to OUT/norm_stats.json for make_config.py."""
    out: dict = {}
    for res in ("fine", "coarse"):
        path = os.path.join(OUT, f"train_{res}.zarr")
        done = _read_done(path)
        g = zarr.open_group(path, mode="r", zarr_format=2)
        means, stds = {}, {}
        for name in CHANNELS:
            s = ss = n = 0.0
            for case, info in done.items():
                a = np.asarray(g[name][::frame_step, info["index"]], dtype=np.float64)
                if name in LOG_SCALES:
                    a = np.log1p(a * LOG_SCALES[name])
                s += a.sum()
                ss += (a * a).sum()
                n += a.size
            mean = s / n
            means[name] = round(float(mean), 6)
            stds[name] = round(float(np.sqrt(ss / n - mean * mean)), 6)
        out[res] = {"means": means, "stds": stds, "n_cases": len(done)}
    out["log_scales"] = LOG_SCALES
    out["frame_step"] = frame_step
    with open(os.path.join(OUT, "norm_stats.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--splits", nargs="*", default=list(SPLITS))
    p.add_argument("--status", action="store_true")
    p.add_argument("--stats", action="store_true",
                   help="also (re)compute train normalization -> norm_stats.json")
    a = p.parse_args()
    if a.status:
        status()
        return 0
    os.makedirs(OUT, exist_ok=True)
    for split in a.splits:
        convert(split)
    status()
    if a.stats:
        print(json.dumps(norm_stats(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
