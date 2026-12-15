"""Calibrate the two interp-baseline runs (two-block PMD with the plain interpolation
baseline, linear in time + bicubic in space, instead of V3; OU or flat r noise) and
write calibration_interp.json.

Runs scripts/v3_baseline/r_statistics.py on the placeholder config
(make_config.py --interp), which applies the model's own baseline to real train
(u6...u22) and held-out (u10) batches, and derives per channel, as calibrate.py does
for V3:
- r_sigma_data_by_channel: RMS of r = x_c - I(tau), I the linear interpolation of the
  coarse endpoints, over the 7 interior frames (coarse-normalized), mean of train and
  held-out;
- d_sigma_data_by_channel: RMS of d = x_f - S D x_f, the fine detail beyond the bicubic
  base S (fine-normalized), mean of train and held-out;
- r_kernel_length_scale_by_channel: best endpoint-pinned OU length for r's temporal
  correlation (fit_r_kernel.py), for the interp + OU run.
Then regenerates video_train_firebench_interp_{ou,flat}.yaml from the result.

No network is involved (no V3), so it runs on the CPU by default (~0.1 min per 3
batches per split).

    python -I calibrate_interp.py                    # 250 batches per split, CPU
    python -I calibrate_interp.py --n-batches 5 --out /tmp/x.json --no-config  # test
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
CONFIG = os.path.join(HERE, "video_train_firebench_interp_ou.yaml")
COV = "/data/pmd/v3_baseline/r_cov_firebench_interp.npz"
LOG = "/data/pmd/v3_baseline/r_statistics_firebench_interp.log"
# A plain detail line (no V3 detail baseline): "    <name>   <rms>"
D_LINE = re.compile(r"^\s+(\S+)\s+([0-9.]+)\s*$")

_spec = importlib.util.spec_from_file_location("calibrate", f"{HERE}/calibrate.py")
cal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cal)  # reuse run_r_statistics, r_sigma_and_ou, SPLIT_LINE


def d_sigma(output: str) -> dict[str, float]:
    per_split: dict[str, dict[str, float]] = {}
    split, in_detail = None, False
    for line in output.splitlines():
        m = cal.SPLIT_LINE.match(line)
        if m:
            split, in_detail = m.group(1), False
            continue
        if line.startswith("detail block d"):
            in_detail = True
            continue
        m = D_LINE.match(line)
        if in_detail and split and m:
            per_split.setdefault(split, {})[m.group(1)] = float(m.group(2))
    if set(per_split) != {"train", "val"}:
        raise SystemExit(f"could not parse the d RMS per split: {per_split}")
    names = list(per_split["train"])
    return {n: float(np.mean([per_split[s][n] for s in per_split])) for n in names}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n-batches", type=int, default=250, help="batches per split")
    p.add_argument("--out", default=os.path.join(HERE, "calibration_interp.json"))
    p.add_argument("--cov", default=COV)
    p.add_argument("--log", default=LOG)
    p.add_argument("--gpu", action="store_true", help="use CUDA_VISIBLE_DEVICES, not CPU")
    p.add_argument("--no-config", action="store_true", help="skip make_config.py")
    a = p.parse_args()

    py = sys.executable
    mc = os.path.join(HERE, "make_config.py")
    if not a.no_config or not os.path.exists(CONFIG):
        # The config r_statistics builds the model from (its sigmas are not used).
        subprocess.run([py, "-I", mc, "--interp"], check=True)
    if not a.gpu:
        os.environ["FME_FORCE_CPU"] = "1"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    cal.CONFIG = CONFIG
    # Without V3, r stays correlated much longer (lengths ~0.2-0.3 of the clip, and the
    # fire channel at calibrate.py's 0.8 ceiling in a quick test): extend the OU grid.
    cal.OU_LENGTHS = np.round(np.arange(0.01, 3.0001, 0.005), 3)
    output = cal.run_r_statistics(a.n_batches, a.cov, a.log)
    ds = d_sigma(output)
    order = list(ds)  # channel order as the model lists them
    rs, ou = cal.r_sigma_and_ou(a.cov)
    result = {
        "r_sigma_data_by_channel": {n: round(rs[n], 4) for n in order},
        "d_sigma_data_by_channel": {n: round(ds[n], 4) for n in order},
        "r_kernel_length_scale_by_channel": {n: ou[n] for n in order},
        "_measured": {
            "baseline": "linear in time, bicubic in space (no V3)",
            "n_batches_per_split": a.n_batches,
            "covariances": a.cov,
            "log": a.log,
            "date": time.strftime("%Y-%m-%d %H:%M"),
        },
    }
    with open(a.out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))
    print(f"wrote {a.out}")
    if not a.no_config:
        subprocess.run([py, "-I", mc, a.out, "--interp"], check=True)
        subprocess.run([py, "-I", mc, a.out, "--interp", "--flat"], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
