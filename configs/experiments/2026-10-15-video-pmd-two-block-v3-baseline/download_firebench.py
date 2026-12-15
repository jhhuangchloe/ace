"""Download the FireBench above-ground-level (AGL) planes from Google's public bucket.

Source: gs://firebench/agl/v2024.04/u{6..22}/ramp{0..30}/fire.zarr (public, no auth;
https://console.cloud.google.com/storage/browser/firebench, cited in Wang et al.,
arXiv:2406.08589). These are the same AGL planes that BLASTNet re-hosts on Kaggle
(https://blastnet.github.io/firebench_wildfire_les), but straight from the source, with
no Kaggle account needed and in zarr instead of raw .dat files.

Each case (9 wind folders x 13 slopes = 117 cases) is one zarr v2 group:
    dims (zag, t, x, y) = (5, 551, 1528, 252), float32
    zag = 0, 1.5, 3, 5, 10 m above ground; t = 250..800 s every 1 s (stored in ms);
    x = 0..1527 m streamwise (inflow/outflow), y = 0..251 m lateral (periodic), 1 m spacing
    variables: u, v, w, theta, rho, T_s (solid/fuel temperature), rho_f (fuel density)
About 15.7 GB compressed per case and 1.84 TB for all 117 cases.

The source chunks are tiny (1 x 1 x 764 x 252, ~38,600 objects per case). Mirroring them
would put ~4.5 million files on NFS, so this script copies each case LOSSLESSLY (same
values, dims, coordinates and attributes) into chunks of (1, 25, 1528, 252), giving
~800 files per case. Each case is written to <case>.zarr.partial, checked against the
source on random frames, then renamed to <case>.zarr. Re-running skips finished cases,
so the script is resumable at case granularity.

Usage (run with the fme env's python, -I so nothing from the cwd is imported):
    python -I download_firebench.py --list
    python -I download_firebench.py --only u6/ramp0            # one case, prints throughput
    python -I download_firebench.py --winds u10                # one wind folder (13 cases)
    python -I download_firebench.py                            # everything (~1.84 TB)
"""

import argparse
import concurrent.futures as cf
import json
import os
import random
import shutil
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
import zarr
from numcodecs import Blosc

BUCKET = "firebench"
PREFIX = "agl/v2024.04/"
HTTP_ROOT = f"https://storage.googleapis.com/{BUCKET}/"
LIST_API = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
DEFAULT_DEST = "/data/pmd/firebench/agl_v2024.04"
T_CHUNK = 25
COMPRESSOR = Blosc(cname="zstd", clevel=3, shuffle=Blosc.SHUFFLE)


def _list_prefixes(prefix: str) -> list[str]:
    out: list[str] = []
    token = None
    while True:
        q = {"prefix": prefix, "delimiter": "/", "fields": "prefixes,nextPageToken"}
        if token:
            q["pageToken"] = token
        with urllib.request.urlopen(
            LIST_API + "?" + urllib.parse.urlencode(q), timeout=60
        ) as r:
            d = json.load(r)
        out += d.get("prefixes", [])
        token = d.get("nextPageToken")
        if not token:
            return out


def list_cases() -> list[str]:
    """Return case ids like 'u6/ramp0', sorted by wind then slope."""
    cases = []
    for wind in _list_prefixes(PREFIX):
        for ramp in _list_prefixes(wind):
            cases.append(ramp[len(PREFIX) :].rstrip("/"))

    def key(c: str):
        w, r = c.split("/")
        return (int(w[1:]), float(r[4:]))

    return sorted(cases, key=key)


def _open_remote(case: str) -> zarr.Group:
    return zarr.open_group(
        HTTP_ROOT + PREFIX + case + "/fire.zarr", mode="r", zarr_format=2
    )


def _local_path(dest: str, case: str) -> str:
    wind, ramp = case.split("/")
    return os.path.join(dest, wind, ramp + ".zarr")


def _with_retries(fn, *args, tries: int = 12):
    # GCS often resets connections mid-transfer under load (ClientPayloadError); a
    # retry after a short back-off always succeeded in testing. Only repeated failures
    # are logged, so the log shows progress rather than routine resets.
    for i in range(tries):
        try:
            return fn(*args)
        except Exception as e:
            if i == tries - 1:
                raise
            wait = min(2**i, 60)
            if i >= 2:
                print(f"    retry {i + 1} after {type(e).__name__} ({wait}s)", flush=True)
            time.sleep(wait)


def copy_case(case: str, dest: str, workers: int, n_check: int) -> float:
    """Copy one case; return GB of uncompressed data written."""
    final = _local_path(dest, case)
    partial = final + ".partial"
    if os.path.exists(partial):
        shutil.rmtree(partial)
    os.makedirs(os.path.dirname(final), exist_ok=True)

    src = _open_remote(case)
    out = zarr.open_group(partial, mode="w", zarr_format=2)
    out.attrs.update(dict(src.attrs))

    data_vars, jobs = [], []
    src_arrs, out_arrs = {}, {}
    for name, arr in src.arrays():
        dims = arr.attrs.get("_ARRAY_DIMENSIONS")
        if arr.ndim == 1:  # coordinates: copy whole
            o = out.create_array(
                name, shape=arr.shape, dtype=arr.dtype, chunks=arr.shape,
                compressors=COMPRESSOR, fill_value=None,
            )
            o[:] = arr[:]
        else:
            nz, nt, nx, ny = arr.shape
            o = out.create_array(
                name, shape=arr.shape, dtype=arr.dtype, chunks=(1, T_CHUNK, nx, ny),
                compressors=COMPRESSOR, fill_value=None,
            )
            data_vars.append(name)
            for z in range(nz):
                for t0 in range(0, nt, T_CHUNK):
                    jobs.append((name, z, t0, min(t0 + T_CHUNK, nt)))
        o.attrs.update(dict(arr.attrs))
        src_arrs[name], out_arrs[name] = arr, o
        if dims is not None:
            o.attrs["_ARRAY_DIMENSIONS"] = dims

    def run(job):
        name, z, t0, t1 = job
        block = _with_retries(lambda: src_arrs[name][z, t0:t1])
        out_arrs[name][z, t0:t1] = block
        return block.nbytes

    nbytes = 0
    t_start = time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        for k, nb in enumerate(ex.map(run, jobs), 1):
            nbytes += nb
            if k % max(1, len(jobs) // 4) == 0 and k < len(jobs):
                print(f"    {case}: {100 * k // len(jobs)}% "
                      f"({(time.time() - t_start) / 60:.1f} min)", flush=True)

    # Spot-check random frames against the source (exact equality, NaNs equal).
    rng = random.Random(case)
    for _ in range(n_check):
        name = rng.choice(data_vars)
        nz, nt = src_arrs[name].shape[:2]
        z, t = rng.randrange(nz), rng.randrange(nt)
        a = _with_retries(lambda: src_arrs[name][z, t])
        b = zarr.open_array(os.path.join(partial, name), mode="r")[z, t]
        if not np.array_equal(a, b, equal_nan=True):
            raise RuntimeError(f"{case}: mismatch in {name}[zag={z}, t={t}]")

    zarr.consolidate_metadata(partial, zarr_format=2)
    os.rename(partial, final)
    return nbytes / 1e9


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dest", default=DEFAULT_DEST)
    p.add_argument("--list", action="store_true", help="list cases and exit")
    p.add_argument("--only", nargs="*", help="case ids, e.g. u6/ramp0")
    p.add_argument("--winds", nargs="*", help="wind folders, e.g. u6 u10")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--n-check", type=int, default=5)
    a = p.parse_args()

    cases = list_cases()
    if a.only:
        cases = [c for c in cases if c in set(a.only)]
    if a.winds:
        cases = [c for c in cases if c.split("/")[0] in set(a.winds)]
    if a.list:
        print("\n".join(cases))
        print(f"{len(cases)} cases")
        return 0

    todo = [c for c in cases if not os.path.exists(_local_path(a.dest, c))]
    print(f"{len(cases)} cases selected, {len(cases) - len(todo)} already done, "
          f"{len(todo)} to copy -> {a.dest}", flush=True)
    t_all = time.time()
    failed: list[str] = []
    # Second pass retries any case that failed in the first, so one bad case never
    # stops the rest of the queue.
    for attempt in (1, 2):
        if attempt == 1:
            queue = todo
        else:
            if not failed:
                break
            queue, failed = failed, []
            print(f"retrying {len(queue)} failed case(s): {queue}", flush=True)
        for i, case in enumerate(queue, 1):
            t0 = time.time()
            try:
                gb = copy_case(case, a.dest, a.workers, a.n_check)
            except Exception as e:
                print(f"[{i}/{len(queue)}] {case}: FAILED ({type(e).__name__}: {e})",
                      flush=True)
                failed.append(case)
                continue
            dt = time.time() - t0
            print(f"[{i}/{len(queue)}] {case}: {gb:.1f} GB raw in {dt / 60:.1f} min "
                  f"({gb / dt * 1e3:.0f} MB/s raw), verified", flush=True)
    status = "DONE" if not failed else f"FINISHED WITH {len(failed)} FAILED {failed}"
    print(f"{status}: {len(todo)} cases in {(time.time() - t_all) / 3600:.2f} h", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
