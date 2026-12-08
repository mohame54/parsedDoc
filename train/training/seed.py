"""One place that seeds a training run. The data side needs nothing from here: every augmented example and every RL page
is drawn from its own seeded generator. This covers the rest: new adapter weights, dropout, shuffling and sampling."""
from __future__ import annotations

import logging
import os
import random

log = logging.getLogger("train.seed")


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Call before the model is built: a new LoRA draws its weights when it is attached.

    `deterministic` also asks PyTorch for the repeatable version of every GPU operation, which is slower. Operations
    that have none only warn, so a run never stops over it."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)                              # every device, CUDA included
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")      # read when CUDA first multiplies matrices
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    log.info("seed %d%s", seed, ", deterministic GPU operations" if deterministic else "")
