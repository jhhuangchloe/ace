"""Run ``python -m fme.downscaling.video_train <config>`` with torch's ``file_system``
tensor-sharing strategy. Used by train_pmd.sh (``torchrun ... run_video_train.py``).

Why: with zarr data the downscaling loader starts its workers with ``forkserver``,
which pickles the dataset and passes every shared tensor to the worker as a file
descriptor, at most ~252 per worker. The FireBench config has one dataset entry per
fire (91 fine + 91 coarse in train, so clips never span two fires), and their
coordinate tensors exceed that limit (``ValueError: too many fds``). ``file_system``
shares tensors by shared-memory file name instead, so no descriptors are passed.
"""

import runpy
import sys

import torch.multiprocessing

torch.multiprocessing.set_sharing_strategy("file_system")
sys.argv = ["fme.downscaling.video_train", *sys.argv[1:]]
runpy.run_module("fme.downscaling.video_train", run_name="__main__", alter_sys=True)
