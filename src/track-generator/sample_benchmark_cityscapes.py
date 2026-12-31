import argparse
import json
from pathlib import Path

import torch
import webdataset as wds
from einops import rearrange
from omegaconf import OmegaConf

from benchmark_utils import atomic_path, quiet, strip_prefixes
from core import get_model
from gpu_noise import NOISE_CHOICES, gpu_noise
from preprocessing import denormalize_points
from seed import seed_everything
from train_raw_cityscapes import sample_latte_raw
from utils.cityscapes import map_to_tuple

ROOT = Path(__file__).resolve().parent
SEEDS = [0, 17, 42, 420, 1729, 10007, 19603, 217830]


def load_model(checkpoints: Path, device):
    cfg = OmegaConf.load(ROOT / "configs/training/cityscapes/patch_size=4/large.yaml")
    ckpt = torch.load(checkpoints / "cityscapes.pth", map_location="cpu", weights_only=True)
    model = get_model(cfg).to(device)
    model.load_state_dict(strip_prefixes(ckpt["model_state_dict"]))
    return model.eval(), cfg.model.nn.trajectory_stride


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoints", type=Path, required=True, help="local copy of Gabrijel/what-happens-next")
    p.add_argument("--data_root", type=Path, required=True, help="folder with validation/*.tar")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--noise_gpu", choices=[*NOISE_CHOICES, "paper"], default="native",
                   help="GPU type whose noise is used (default: native; use 'paper' to emulate the paper's per-clip GPUs)")
    p.add_argument("--clips", nargs="+", help="sample only these clips")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1, help="split the clips over several processes")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    device = torch.device(a.device)

    with open(ROOT / "configs/benchmarks/cityscapes_noise_gpus.json") as f:
        paper_clip_gpu = {clip: gpu for gpu, clips in json.load(f).items() for clip in clips}

    tars = sorted(str(x) for x in (a.data_root / "validation").glob("*.tar"))
    assert tars, f"no tars in {a.data_root / 'validation'}"
    model, stride = load_model(a.checkpoints, device)

    def path(clip, seed):
        return a.out / clip / f"seed={seed}" / "gridtracks56x112.pt"

    index = -1

    def wanted(sample):
        nonlocal index
        clip = sample["__key__"]
        if (a.clips and clip not in a.clips) or (not a.clips and clip not in paper_clip_gpu):
            return False
        index += 1
        return index % a.num_shards == a.shard and not all(path(clip, s).exists() for s in SEEDS)

    data = wds.DataPipeline(wds.SimpleShardList(tars), wds.tarfile_to_samples(), wds.select(wanted), wds.decode(),
                            wds.map(map_to_tuple()), wds.batched(1))
    done = 0
    for _, _, features, (clip,) in data:
        noise_gpu = paper_clip_gpu.get(clip, "native") if a.noise_gpu == "paper" else a.noise_gpu
        for seed in SEEDS:
            if path(clip, seed).exists():
                continue
            seed_everything(seed)
            with gpu_noise(noise_gpu, seed), quiet():
                x = sample_latte_raw(model, features[:, 1:, :], device, stride, method="euler", steps=10)
            x = denormalize_points(rearrange(x, "b t c h w -> b t (h w) c"), 448, 224).cpu().contiguous()
            assert x.shape == (1, 30, 56 * 112, 2) and torch.isfinite(x).all()
            with atomic_path(path(clip, seed)) as tmp:
                torch.save(x.clone(), tmp)
        done += 1
        print(f"{done} clips, last {clip}", flush=True)


if __name__ == "__main__":
    main()
    print("done.")
