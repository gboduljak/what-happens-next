import contextlib
import os
from pathlib import Path

import numpy as np
import torch


@contextlib.contextmanager
def quiet():
    with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
        yield


@contextlib.contextmanager
def atomic_path(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{os.getpid()}.{path.name}")
    yield tmp
    os.replace(tmp, path)


def strip_prefixes(state_dict):
    return {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in state_dict.items()}


LIBERO_SUITES = {
    "atm": ["libero_90", "libero_10"],
    "tra-moe": ["libero_goal", "libero_object", "libero_spatial", "libero_10"],
}


def libero_eval_points(tracks: np.ndarray, var_threshold=10, num_points=32, seed=42):
    x = torch.from_numpy(tracks).permute(1, 0, 2).contiguous()  # [t, n, 2]
    moving = torch.where(torch.var(x, dim=0).sum(dim=-1) > var_threshold)[0]
    if len(moving) < num_points:
        return None
    order = torch.randperm(len(moving), generator=torch.Generator().manual_seed(seed))
    return moving[order[:num_points]].numpy()
