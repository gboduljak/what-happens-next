import argparse
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from transformers import AutoImageProcessor, AutoModel

from benchmark_utils import LIBERO_SUITES, atomic_path, libero_eval_points, quiet, strip_prefixes
from core import get_model
from gpu_noise import NOISE_CHOICES, gpu_noise
from nn_latte_vae import LatteVAE
from sample_libero_benchmark import get_sampling_seed, sample_rollout_tracks_latent
from seed import seed_everything

ROOT = Path(__file__).resolve().parent
MODELS = {  # config, model, trajectory VAE
    "atm": ("atm", "libero_atm.pth", "libero_atm_vae.pth"),
    "tra-moe": ("tra-moe", "libero_tra-moe.pth", "libero_tra-moe_vae.pth"),
}
DINO = "facebook/dinov2-large"
DINO_REVISION = "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
CAMERAS = ("agent", "gripper")
SHARD_SIZE, BATCH_SIZE = 256, 8


def load_models(checkpoints: Path, split: str, device):
    config, model_ckpt, vae_ckpt = MODELS[split]
    cfg = OmegaConf.load(ROOT / f"configs/training/libero/{config}/latent/base.yaml")
    model = get_model(cfg).to(device)
    model.load_state_dict(strip_prefixes(torch.load(checkpoints / model_ckpt, map_location="cpu",
                                                    weights_only=True)["model_state_dict"]))
    vae = LatteVAE(encoder_depth=12, decoder_depth=12, hidden_size=384, patch_size=4, num_heads=6, in_channels=2,
                   latent_channels=8, input_size=64, num_frames=16, num_frame_tokens=81, frame_features_dim=1024,
                   learn_sigma=False)
    vae.load_state_dict(strip_prefixes(torch.load(checkpoints / vae_ckpt, map_location="cpu",
                                                  weights_only=True)["model_state_dict"]))
    vae_scale = 1.0 / torch.tensor(cfg.model.vae.scale, device=device)
    return model.eval(), vae.to(device).eval(), vae_scale, cfg.model.nn.trajectory_stride


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=list(MODELS), required=True)
    p.add_argument("--checkpoints", type=Path, required=True, help="local copy of Gabrijel/what-happens-next")
    p.add_argument("--data_root", type=Path, required=True, help="folder with atm/ and tra-moe/")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--suites", nargs="+", help="default: all suites of the split")
    p.add_argument("--rollouts", type=int, nargs="+", default=list(range(8)))
    p.add_argument("--noise_gpu", choices=NOISE_CHOICES, default="native",
                   help="GPU type whose noise is used (default: native; e.g. 'a40' to emulate A40 noise)")
    p.add_argument("--save_grid", action="store_true", help="save the whole grid (about 1 MB per window and rollout)")
    p.add_argument("--dino", default=DINO, help="DINOv2-large, model name or local folder")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1, help="split the work over several processes (256 windows each)")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    device = torch.device(a.device)

    work = []
    for suite in a.suites or LIBERO_SUITES[a.split]:
        root = a.data_root / a.split / suite / "validation"
        windows = sorted(x.name for x in root.iterdir() if x.is_dir())
        work += [(suite, root, windows[i:i + SHARD_SIZE]) for i in range(0, len(windows), SHARD_SIZE)]
    work = work[a.shard::a.num_shards]

    model, vae, vae_scale, stride = load_models(a.checkpoints, a.split, device)
    kwargs = {} if Path(a.dino).exists() else {"revision": DINO_REVISION}
    processor = AutoImageProcessor.from_pretrained(a.dino, do_resize=False, do_center_crop=False, **kwargs)
    dino = AutoModel.from_pretrained(a.dino, **kwargs).to(device).eval()

    @torch.inference_mode()
    def frame_features(frames):
        inputs = processor(images=frames, return_tensors="pt").to(device)
        return dino(**inputs).last_hidden_state.clone()

    for n, (suite, root, windows) in enumerate(work):
        points = {}  # only decides what is saved, the model never sees it
        for w in windows:
            idx = {c: libero_eval_points(np.load(root / w / c / "tracks.npy")) for c in CAMERAS}
            if all(i is not None for i in idx.values()):
                points[w] = idx

        def path(rollout, window):
            return a.out / suite / f"rollout={rollout:02d}" / f"{window}.npz"

        # The random numbers run on from batch to batch, so an incomplete shard starts again from its first batch.
        rollouts = [r for r in a.rollouts if not all(path(r, w).exists() for w in points)]
        batches = []
        for i in range(0, len(windows), BATCH_SIZE) if rollouts else ():
            batch = windows[i:i + BATCH_SIZE]
            text = [torch.from_numpy(np.stack([np.load(root / w / f"instruction_features__{k}.npy") for w in batch]))
                    for k in ("last_hidden_state", "text_embeds")]
            features = {c: frame_features([np.load(root / w / c / "frames.npy", mmap_mode="r")[0] for w in batch])
                        for c in CAMERAS}
            batches.append((batch, text, features))
        for rollout in rollouts:
            seed = get_sampling_seed(rollout)
            seed_everything(seed)
            with gpu_noise(a.noise_gpu, seed), quiet():
                for batch, text, features in batches:
                    tracks = {c: sample_rollout_tracks_latent(model, vae, vae_scale, features[c], *text, rollout, stride,
                                                              device).numpy() for c in CAMERAS}
                    for i, w in enumerate(batch):
                        if w not in points:
                            continue
                        pred = {c: tracks[c][i] for c in CAMERAS}
                        if not a.save_grid:
                            pred = {c: x.reshape(16, -1, 2)[:, points[w][c]] for c, x in pred.items()}
                        with atomic_path(path(rollout, w)) as tmp:
                            np.savez(tmp, **{f"pred_{c}_trajectories": x for c, x in pred.items()})
        print(f"{n + 1}/{len(work)}: {suite}, {len(points)} of {len(windows)} windows evaluated", flush=True)


if __name__ == "__main__":
    main()
    print("done.")
