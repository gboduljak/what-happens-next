import argparse
import io
import tarfile
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from omegaconf import OmegaConf

from benchmark_utils import atomic_path, quiet
from gpu_noise import NOISE_CHOICES, gpu_noise
from nn_latte_rectangular import Latte
from preprocessing import denormalize_points
from seed import seed_everything
from train_raw_phys101 import sample_latte_raw

ROOT = Path(__file__).resolve().parent
CKPT = "physics101.pth"
VIEWS = ("camera", "kinect")
BATCH_SIZE = 4
SEED = 1608637542  # first value of np.random.seed(42); np.random.randint(0, 2**32, size=65, dtype=np.uint32)


def load_model(checkpoints: Path, device):
    cfg = OmegaConf.load(ROOT / "configs/training/phys101/base.yaml")
    nn = cfg.model.nn
    model = Latte(
        depth=12,
        hidden_size=384,
        patch_size=nn.patch_size,
        learn_sigma=False,
        num_heads=6,
        in_channels=nn.in_channels,
        num_frames=nn.get("trajectory_length", 24),
        frame_features_dim=nn.get("frame_features_dim", 384),
        input_size=nn.input_size,
        text_embed_dim=nn.get("text_embed_dim", None),
        num_frame_tokens=nn.get("num_frame_tokens", 256),
        latent=nn.get("latent", True),
        num_horizontal_frame_tokens=33,
        num_vertical_frame_tokens=18,
    ).to(device)
    model.load_state_dict(torch.load(checkpoints / CKPT, map_location="cpu", weights_only=True)["model_state_dict"])
    return model.eval(), nn.trajectory_stride


def list_clips(tar_path: Path):
    with tarfile.open(tar_path) as tar:
        return [n.split(".")[0] for n in tar.getnames() if n.endswith(".camera_features.npy")]


def load_features(tar_path: Path, clips, view):
    with tarfile.open(tar_path) as tar:
        arrays = [np.load(io.BytesIO(tar.extractfile(f"{c}.{view}_features.npy").read())) for c in clips]
    return torch.from_numpy(np.stack(arrays))[:, 1:, :]  # without the CLS token


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoints", type=Path, required=True, help="local copy of Gabrijel/what-happens-next")
    p.add_argument("--data_root", type=Path, required=True, help="folder with validation/*.tar")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--noise_gpu", choices=NOISE_CHOICES, default="native",
                   help="GPU type whose noise is used (default: native; use 'quadro_rtx' to match paper Table 8)")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1, help="split the work over several processes")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    device = torch.device(a.device)

    tars = sorted((a.data_root / "validation").glob("*.tar"))
    clips = {t: list_clips(t) for t in tars}
    names = sorted(f"{c}_{v}" for t in tars for c in clips[t] for v in VIEWS)
    assert len(names) == 1456, f"expected 1456 views, found {len(names)}"
    batches = [(t, clips[t][i:i + BATCH_SIZE], v) for t in tars for i in range(0, len(clips[t]), BATCH_SIZE) for v in VIEWS]
    batches = batches[a.shard::a.num_shards]
    batches = [b for b in batches if not all((a.out / f"{c}_{b[2]}.npy").exists() for c in b[1])]
    print(f"{len(batches)} batches to do", flush=True)

    model, stride = load_model(a.checkpoints, device)

    def sample(features):
        with quiet():
            x = sample_latte_raw(model, features, device, stride, method="euler", steps=10)
        x = denormalize_points(rearrange(x, "b t c h w -> b t (h w) c"), 464, 256)
        return x.cpu().numpy().astype(np.float32)

    for n, (tar, batch, view) in enumerate(batches):
        features = load_features(tar, batch, view)
        seed_everything(SEED)
        with gpu_noise(a.noise_gpu, SEED):
            samples = sample(features)[:, None]
        for clip, x in zip(batch, samples):
            assert x.shape[1:] == (30, 1856, 2) and np.isfinite(x).all()
            with atomic_path(a.out / f"{clip}_{view}.npy") as tmp, open(tmp, "wb") as f:
                np.save(f, x)
        if n % 20 == 0 or n + 1 == len(batches):
            print(f"{n + 1}/{len(batches)}", flush=True)


if __name__ == "__main__":
    main()
    print("done.")
