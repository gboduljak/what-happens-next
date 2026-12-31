import contextlib

import numpy as np
import torch
import torch.distributions.normal as torch_normal

# On CUDA, torch.randn depends on the GPU type: it splits the work over at most this many blocks of 256 threads.
GPU_BLOCKS = {
    "a40": 504,
    "a6000": 504,
    "a30": 448,
    "l40s": 852,
    "h100": 1056,
    "quadro_rtx": 288,
    "p40": 240,
}
NOISE_CHOICES = ["native", *GPU_BLOCKS]
MASK = 0xFFFFFFFF


def _philox(c0, c1, c2, c3, k0, k1):
    for _ in range(10):
        p0, p1 = c0 * 0xD2511F53, c2 * 0xCD9E8D57
        c0, c1, c2, c3 = (
            ((p1 >> 32) & MASK) ^ c1 ^ k0,
            p1 & MASK,
            ((p0 >> 32) & MASK) ^ c3 ^ k1,
            p0 & MASK,
        )
        k0, k1 = (k0 + 0x9E3779B9) & MASK, (k1 + 0xBB67AE85) & MASK
    return c0, c1, c2, c3


def _box_muller(x, y):
    u = x.float() * 2.3283064e-10 + 2.3283064e-10 / 2
    v = y.float() * 1.46291807e-09 + 1.46291807e-09 / 2
    s = torch.sqrt(-2.0 * torch.log(u))
    return torch.sin(v) * s, torch.cos(v) * s


class NoiseStream:
    def __init__(self, seed: int, blocks: int):
        self.seed, self.blocks, self.counter = int(seed), blocks, 0

    def randn(self, shape, device) -> torch.Tensor:
        n = int(np.prod(shape))
        threads = 256 * min((n + 255) // 256, self.blocks)
        thread = torch.arange(threads, device=device, dtype=torch.int64)
        zero = torch.zeros_like(thread)
        values = []
        for _ in range((n - 1) // (4 * threads) + 1):
            r = _philox(zero + self.counter, zero, thread, zero, self.seed & MASK, self.seed >> 32)
            values += [*_box_muller(r[0], r[1]), *_box_muller(r[2], r[3])]
            self.counter += 1
        return torch.cat(values)[:n].reshape(tuple(shape))


@contextlib.contextmanager
def gpu_noise(gpu: str, seed: int):
    if gpu == "native":
        yield
        return
    blocks = GPU_BLOCKS[gpu]
    global_stream = NoiseStream(seed, blocks)
    streams = {}  # id(generator) -> (generator, stream)
    randn, standard_normal = torch.randn, torch_normal._standard_normal

    def emulated_randn(*size, generator=None, device=None, **kwargs):
        size = tuple(size[0]) if len(size) == 1 and not isinstance(size[0], int) else size
        if device is None or torch.device(device).type != "cuda":
            return randn(size, generator=generator, device=device, **kwargs)
        if generator is None:
            return global_stream.randn(size, device)
        if id(generator) not in streams:
            streams[id(generator)] = (generator, NoiseStream(generator.initial_seed(), blocks))
        return streams[id(generator)][1].randn(size, device)

    def emulated_standard_normal(shape, dtype, device):
        assert dtype == torch.float32 and torch.device(device).type == "cuda"
        return global_stream.randn(shape, device)

    torch.randn, torch_normal._standard_normal = emulated_randn, emulated_standard_normal
    try:
        yield
    finally:
        torch.randn, torch_normal._standard_normal = randn, standard_normal
