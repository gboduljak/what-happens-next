import argparse
import io
import json
import tarfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from benchmark_utils import LIBERO_SUITES, libero_eval_points

CITYSCAPES_SEEDS = [0, 17, 42, 420, 1729, 10007, 19603, 217830]


def errors(samples, gt):
    return ([F.mse_loss(x, gt).item() for x in samples], F.mse_loss(samples.mean(dim=0), gt).item())


def read_array(tar, name):
    return torch.from_numpy(np.load(io.BytesIO(tar.extractfile(name).read())))


def score_cityscapes_tar(samples, tar_path):
    torch.set_num_threads(1)
    rows, missing = [], []
    with tarfile.open(tar_path) as tar:
        for name in [n for n in tar.getnames() if n.endswith(".trajectories__trajectories.npy")]:
            clip = name.split(".")[0]
            paths = [samples / clip / f"seed={s}" / "gridtracks56x112.pt" for s in CITYSCAPES_SEEDS]
            if not all(p.exists() for p in paths):
                missing.append(clip)
                continue
            gt = read_array(tar, name).reshape(56, 112, 30, 2)[::2, ::2].permute(2, 0, 1, 3)
            x = torch.cat([torch.load(p, weights_only=True) for p in paths]).reshape(-1, 30, 56, 112, 2)[:, :, ::2, ::2]
            rows.append(errors(x, gt))
    return rows, missing


def score_cityscapes(a, pool):
    parts = list(pool.map(partial(score_cityscapes_tar, a.samples), sorted((a.data_root / "validation").glob("*.tar"))))
    rows, missing = [r for p in parts for r in p[0]], [m for p in parts for m in p[1]]
    single, mean_track = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    result = {"MeanT": mean_track.mean(), "Mean": single.mean(), "Min": single.min(axis=1).mean()}
    print(f"{len(rows)} clips scored, {len(missing)} without samples {missing[:5]}")
    print("".join(f"{x:>10s}" for x in result))
    print("".join(f"{x:10.2f}" for x in result.values()))
    return {**{k: float(v) for k, v in result.items()}, "clips": len(rows), "clips_without_samples": missing}


def score_libero_window(samples, rollouts, job):
    torch.set_num_threads(1)
    suite, window = job
    tracks = {camera: np.load(window / camera / "tracks.npy") for camera in ("agent", "gripper")}  # [h * w, t, 2]
    points = {camera: libero_eval_points(gt) for camera, gt in tracks.items()}
    if any(idx is None for idx in points.values()):
        return None
    out = {}
    for camera, gt in tracks.items():
        idx, pred = points[camera], []
        for r in range(rollouts):
            with np.load(samples / suite / f"rollout={r:02d}" / f"{window.name}.npz") as f:
                x = f[f"pred_{camera}_trajectories"]
            pred.append(x if x.shape == (16, len(idx), 2) else x.reshape(16, -1, 2)[:, idx])
        out[camera] = errors(torch.from_numpy(np.stack(pred)), torch.from_numpy(gt[idx]).permute(1, 0, 2))
    return out


def score_libero(a, pool):
    result = {}
    print("MSE, side / effector camera")
    for suite in a.suites or LIBERO_SUITES[a.split]:
        windows = sorted(x for x in (a.data_root / a.split / suite / "validation").iterdir() if x.is_dir())
        jobs = [(suite, w) for w in windows]
        rows = [r for r in pool.map(partial(score_libero_window, a.samples, a.rollouts), jobs, chunksize=8) if r]
        single = np.array([[r[c][0] for c in ("agent", "gripper")] for r in rows])  # [window, camera, rollout]
        table = {f"MeanT, k={a.rollouts}": np.array([[r[c][1] for c in ("agent", "gripper")] for r in rows]).mean(axis=0)}
        for k in [k for k in (1, 2, 4, 8) if k <= a.rollouts]:
            table[f"Mean, k={k}"] = single[..., :k].mean(axis=(0, 2))
            table[f"Min, k={k}"] = single[..., :k].min(axis=2).mean(axis=0)
        print(f"\n{suite}: {len(rows)} of {len(windows)} windows evaluated")
        for name, (side, effector) in table.items():
            print(f"  {name:11s} {side:7.2f} / {effector:6.2f}")
        result[suite] = {"windows": len(rows), **{k: v.tolist() for k, v in table.items()}}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("benchmark", choices=["cityscapes", "libero"])
    p.add_argument("--data_root", type=Path, required=True)
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--split", choices=list(LIBERO_SUITES), help="LIBERO only")
    p.add_argument("--suites", nargs="+", help="LIBERO only, default: all suites of the split")
    p.add_argument("--rollouts", type=int, default=8, help="LIBERO only")
    p.add_argument("--output", type=Path, help="also save the numbers as json")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.benchmark == "libero" and a.split is None:
        p.error("libero needs --split atm or --split tra-moe")
    with ProcessPoolExecutor(a.workers) as pool:
        result = {"cityscapes": score_cityscapes, "libero": score_libero}[a.benchmark](a, pool)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
