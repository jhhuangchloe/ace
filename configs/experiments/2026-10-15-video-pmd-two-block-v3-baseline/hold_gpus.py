"""Hold GPU memory so other jobs can't take the devices.

Usage:
    python hold_gpus.py --gpus 0,1,2,3 --gib 70

Allocates --gib GiB on each listed GPU and sleeps until killed (SIGTERM/SIGINT),
at which point the memory is released.
"""

import argparse
import signal
import sys
import time

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--gib", type=float, default=70.0)
    args = parser.parse_args()

    gpus = [int(g) for g in args.gpus.split(",")]
    nbytes = int(args.gib * 2**30)
    held = []
    for g in gpus:
        free, total = torch.cuda.mem_get_info(g)
        if free < nbytes:
            sys.exit(
                f"GPU {g}: only {free / 2**30:.1f} GiB free, need {args.gib} GiB"
            )
        held.append(torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{g}"))
        free, _ = torch.cuda.mem_get_info(g)
        print(
            f"GPU {g}: holding {args.gib} GiB ({free / 2**30:.1f} GiB left free)",
            flush=True,
        )

    def _release(signum, frame):
        print(f"signal {signum}: releasing GPUs {gpus}", flush=True)
        sys.exit(0)

    signal.signal(signal.SIGTERM, _release)
    signal.signal(signal.SIGINT, _release)
    print("holding; kill this process to release", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
