"""Calibrate the two-block PMD config with the trained FireBench V3 (README step 5).

1. Runs scripts/v3_baseline/r_statistics.py on the placeholder config (which already
   points at /data/pmd/v3_baseline/v3_firebench.pt): V3 on real train (u6...u22) and
   held-out (u10) batches, measuring the residuals the diffusion model will generate.
2. Derives, per channel:
   - r_sigma_data_by_channel: RMS of the coarse residual r = x_c - V3 over the 7
     interior frames (coarse-normalized), mean of the train and held-out values
     (the same number r_statistics.py prints);
   - d_sigma_data_by_channel: RMS of the fine detail d after V3's fine-scale baseline
     (fine-normalized), mean of train and held-out, parsed from r_statistics' output;
   - r_kernel_length_scale_by_channel: best endpoint-pinned OU length (fraction of the
     8 s clip) for the temporal correlation of r, as scripts/v3_baseline/fit_r_kernel.py
     fits it (its table is printed too).
3. Writes calibration.json (this folder) and regenerates video_train_firebench_v3_ou.yaml
   from it with make_config.py.

Run from anywhere with the fme env; uses one GPU (CUDA_VISIBLE_DEVICES, default 0).
It needs a few GiB, so it fits next to hold_gpus.py's 70 GiB on a 95 GiB card.

    python -I calibrate.py                      # 250 batches per split (default)
    python -I calibrate.py --n-batches 5 --out /tmp/x.json --no-config   # quick test
    python -I calibrate.py --reuse              # refit from the saved covariances/log
"""

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ACE = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CONFIG = os.path.join(HERE, "video_train_firebench_v3_ou.yaml")
V3_CKPT = "/data/pmd/v3_baseline/v3_firebench.pt"
COV = "/data/pmd/v3_baseline/r_cov_firebench.npz"
LOG = "/data/pmd/v3_baseline/r_statistics_firebench.log"
# OU lengths tried (fraction of the 8 s clip). fit_r_kernel.py's own grid starts at 0.1,
# but after V3 most FireBench channels decorrelate faster than that (lag-1 correlation
# 0.03-0.24), so the fit sat on the 0.1 floor; this grid reaches 0.01 (0.08 s).
OU_LENGTHS = np.round(np.arange(0.01, 0.8001, 0.005), 3)
D_LINE = re.compile(r"^\s+(\S+)\s+([0-9.]+)\s+after V3 fine baseline\s+([0-9.]+)")
SPLIT_LINE = re.compile(r"^== (\w+):")


def _fit_r_kernel():
    path = os.path.join(ACE, "scripts", "v3_baseline", "fit_r_kernel.py")
    spec = importlib.util.spec_from_file_location("fit_r_kernel", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.LENGTHS = OU_LENGTHS  # also used by its main(), which prints the table
    return module


def run_r_statistics(n_batches: int, cov: str, log: str) -> str:
    env = dict(os.environ, PYTHONPATH=ACE, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    cmd = [sys.executable, "-u", os.path.join(ACE, "scripts/v3_baseline/r_statistics.py"),
           CONFIG, cov, str(n_batches)]
    print(f"running on GPU {env['CUDA_VISIBLE_DEVICES']}: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    lines = []
    with open(log, "w") as f, subprocess.Popen(
        cmd, cwd=ACE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ) as p:
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(line)
            lines.append(line)
    if p.returncode != 0:
        raise SystemExit(f"r_statistics.py failed (exit {p.returncode}); log: {log}")
    print(f"r_statistics.py done in {(time.time() - t0) / 60:.1f} min; log: {log}")
    return "".join(lines)


def d_sigma(output: str) -> dict[str, float]:
    per_split: dict[str, dict[str, float]] = {}
    split = None
    for line in output.splitlines():
        m = SPLIT_LINE.match(line)
        if m:
            split = m.group(1)
            continue
        m = D_LINE.match(line)
        if m and split:
            per_split.setdefault(split, {})[m.group(1)] = float(m.group(3))
    if set(per_split) != {"train", "val"}:
        raise SystemExit(f"could not parse the V3-detail d RMS per split: {per_split}")
    names = list(per_split["train"])
    return {n: float(np.mean([per_split[s][n] for s in per_split])) for n in names}


def r_sigma_and_ou(cov: str) -> tuple[dict[str, float], dict[str, float]]:
    fk = _fit_r_kernel()
    data = np.load(cov)
    names = sorted({k.split("|")[2] for k in data.files})
    sigma, length = {}, {}
    for n in names:
        sigma[n] = float(np.mean(
            [np.sqrt(np.trace(data[f"{s}|base|{n}"]) / fk.N) for s in ("train", "val")]))
        corr = fk.correlation((data[f"train|base|{n}"] + data[f"val|base|{n}"]) / 2)
        errors = [fk.misfit(corr, fk.ou(ell)) for ell in fk.LENGTHS]
        length[n] = float(fk.LENGTHS[int(np.argmin(errors))])
    print("\n== fit_r_kernel.py")
    fk.main(cov)
    return sigma, length


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n-batches", type=int, default=250, help="batches per split")
    p.add_argument("--out", default=os.path.join(HERE, "calibration.json"))
    p.add_argument("--cov", default=COV)
    p.add_argument("--log", default=LOG)
    p.add_argument("--no-config", action="store_true", help="skip make_config.py")
    p.add_argument("--reuse", action="store_true",
                   help="skip r_statistics.py; refit from the saved --cov and --log")
    a = p.parse_args()
    if not os.path.exists(V3_CKPT):
        raise SystemExit(f"{V3_CKPT} missing: train and export V3 first (train_v3.sh)")

    if a.reuse:
        output = open(a.log).read()
        m = re.search(r"\n== train: (\d+) patches", output)
        if m:  # 4 patches per batch
            a.n_batches = int(m.group(1)) // 4
    else:
        output = run_r_statistics(a.n_batches, a.cov, a.log)
    d = d_sigma(output)
    r, ou = r_sigma_and_ou(a.cov)
    order = list(d)  # model.out_names order
    calib = {
        "r_sigma_data_by_channel": {n: round(r[n], 4) for n in order},
        "d_sigma_data_by_channel": {n: round(d[n], 4) for n in order},
        "r_kernel_length_scale_by_channel": {n: ou[n] for n in order},
        "_measured": {
            "v3_checkpoint": V3_CKPT,
            "n_batches_per_split": a.n_batches,
            "covariances": a.cov,
            "log": a.log,
            "date": time.strftime("%Y-%m-%d %H:%M"),
        },
    }
    with open(a.out, "w") as f:
        json.dump(calib, f, indent=1)
    print(f"\nwrote {a.out}:\n{json.dumps(calib, indent=1)}")
    if not a.no_config:
        subprocess.run([sys.executable, "-I", os.path.join(HERE, "make_config.py"), a.out],
                       check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
