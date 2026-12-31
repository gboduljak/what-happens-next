import argparse
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from omegaconf import OmegaConf
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from benchmark_utils import atomic_path, quiet, strip_prefixes
from core import get_model
from nn_latte_vae import LatteVAE
from sample_kubric_benchmark import DINO, DINO_REVISION, get_sampling_seed
from seed import seed_everything
from train_latent import sample_latte_latte_vae
from vae import decode_tracks_latte

ROOT = Path(__file__).resolve().parent


def load_models(checkpoints: Path, device):
    cfg = OmegaConf.load(ROOT / "configs/training/kubric/movi_a/latent/large.yaml")
    model = get_model(cfg)
    model.load_state_dict(strip_prefixes(torch.load(checkpoints / "kubric.pth", map_location="cpu",
                                                    weights_only=True)["model_state_dict"]))
    vae = LatteVAE(encoder_depth=12, decoder_depth=12, hidden_size=384, patch_size=2, num_heads=6, in_channels=2,
                   latent_channels=8, input_size=32, num_frames=24, learn_sigma=False)
    vae.load_state_dict(strip_prefixes(torch.load(checkpoints / "kubric_vae.pth", map_location="cpu",
                                                  weights_only=True)["model_state_dict"]))
    vae_scale = 1.0 / torch.tensor(cfg.model.vae.scale, device=device)
    return model.to(device).eval(), vae.to(device).eval(), vae_scale, cfg.model.nn.trajectory_stride


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoints", type=Path, required=True, help="local copy of Gabrijel/what-happens-next")
    p.add_argument("--data_root", type=Path, required=True, help="folder with 256x256/train")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["rval", "rood"], default="rval", help="rood: out-of-distribution objects")
    p.add_argument("--sequences", nargs="+", help="sample only these sequences")
    p.add_argument("--dino", default=DINO, help="DINOv2-small, model name or local folder")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1, help="split the sequences over several processes")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    device = torch.device(a.device)

    prefix = f"movi_a_{a.split}_"
    sequences = sorted(x for x in (a.data_root / "256x256/train").iterdir() if x.name.startswith(prefix))
    assert len(sequences) == 1024, f"expected 1024 sequences, found {len(sequences)}"
    if a.sequences:
        sequences = [x for x in sequences if x.name in a.sequences]
    sequences = [x for x in sequences[a.shard::a.num_shards] if not (a.out / x.name / "gridtracks32x32.pt").exists()]
    print(f"{len(sequences)} sequences to do", flush=True)

    model, vae, vae_scale, stride = load_models(a.checkpoints, device)
    kwargs = {} if Path(a.dino).exists() else {"revision": DINO_REVISION}
    processor = AutoImageProcessor.from_pretrained(a.dino, **kwargs)
    dino = AutoModel.from_pretrained(a.dino, **kwargs).to(device).eval()

    for n, sequence in enumerate(sequences):
        name = sequence.name.removeprefix(prefix)
        frame = torch.from_numpy(np.array(Image.open(sequence / f"{name}_00.png")))[None]
        seed = get_sampling_seed(int(name.split("-")[-1]))
        seed_everything(seed)
        rng = torch.Generator(device).manual_seed(seed)
        with quiet():
            z = sample_latte_latte_vae(model, vae, vae_scale, dino, processor, frame, device, stride, method="euler",
                                       steps=10, atol=1e-7, rtol=1e-7, rng=rng)
            x = decode_tracks_latte(vae, vae_scale, dino, processor, z, frame.unsqueeze(1), device)
        x = rearrange(x, "k t h w d -> k t (h w) d").detach().cpu().contiguous()
        assert x.shape == (1, 24, 1024, 2) and torch.isfinite(x).all()
        with atomic_path(a.out / sequence.name / "gridtracks32x32.pt") as tmp:
            torch.save(x.clone(), tmp)
        if n % 32 == 0 or n + 1 == len(sequences):
            print(f"{n + 1}/{len(sequences)}", flush=True)


if __name__ == "__main__":
    main()
    print("done.")
