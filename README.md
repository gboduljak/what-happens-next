# What Happens Next? Anticipating Future Motion by Generating Point Trajectories

<h2 align="center">ICLR 2026</h2>

<p align="center">
  <a href="https://gabrijel-boduljak.com/" target="_blank" rel="noopener noreferrer">Gabrijel Boduljak</a> |
  <a href="https://karazijal.github.io/" target="_blank" rel="noopener noreferrer">Laurynas Karazija</a> |
  <a href="https://eng.ox.ac.uk/people/iro-laina" target="_blank" rel="noopener noreferrer">Iro Laina</a> |
  <a href="https://chrirupp.github.io/" target="_blank" rel="noopener noreferrer">Christian Rupprecht</a> |
  <a href="https://www.robots.ox.ac.uk/~vedaldi/" target="_blank" rel="noopener noreferrer">Andrea Vedaldi</a>
</p>

<div align="center">
  <span><a href="https://www.robots.ox.ac.uk/~vgg/">VGG, University of Oxford</a></span>
</div>

<div align="center">
  New in v2.0.0: see the <a href="./CHANGELOG.md">changelog</a>
</div>

<br/>

<div align="center" >
  <strong>Abstract</strong>
  <p align="left">
    We consider the problem of forecasting motion from a single image, i.e., predicting
    how objects in the world are likely to move, without the ability to observe other
    parameters such as the object velocities or the forces applied to them. We formulate
    this task as conditional generation of dense trajectory grids with a model that
    closely follows the architecture of modern video generators but outputs motion
    trajectories instead of pixels. This approach captures scene-wide dynamics and
    uncertainty, yielding more accurate and diverse predictions than prior regressors
    and generators. Although recent state-of-the-art video generators are often regarded
    as world models, we show that they struggle with forecasting motion from a single
    image, even in simple physical scenarios such as falling blocks or mechanical
    object interactions, despite fine-tuning on such data. We show that this limitation
    arises from the overhead of generating pixels rather than directly modeling motion
  </p>
</div>

## Method

<div align="center">
  <img src="./teaser.svg" style="vertical-align: middle; margin-right: 8px; margin-bottom: 8px; " />
</div>

**An overview of our method.** Given an input image $`\mathbf{I}`$ and a grid of query points, we predict $`T`$ future point trajectories. Rather than generating raw point trajectories, for computational efficiency, we operate within the latent space of a trajectory VAE (encoder $`\phi`$, decoder $`\psi`$). Specifically, we employ a latent flow matching denoiser to generate trajectory latents $`\mathbf{z} \in \mathbb{R}^{T \times h \times w \times d}`$. conditioned on the input image $`\mathbf{I}`$ DINO patch features $`\mathbf{f}`$. These are subsequently decoded into a final grid of point trajectories $`\mathbf{x} \in \mathbb{R}^{T \times H \times W \times 2}`$. Our method generates diverse and plausible future motion.

## Instructions

### Inference

1. Reproduce `conda` environment using `environment.yml` in `src/track-generator` folder.
2. Download [preprocessed demo data](https://huggingface.co/datasets/Gabrijel/what-happens-next-demo). Move this to `datasets` folder in `src/track-generator` or create a symlink.
3. Download [pretrained model checkpoints](https://huggingface.co/Gabrijel/what-happens-next) to the `checkpoints` folder in `src/track-generator`.
4. Open one of demo notebooks (e.g. `kubric_demo.ipynb`).
5. The notebooks and `configs` use the `checkpoints` folder. Adjust the paths if your checkpoints are elsewhere.
6. Run the notebook. The notebook will run sampling and should reproduce `demos` folder.

### Results

These steps reproduce our rows in the following tables of the paper.

| Table | Benchmark | Checkpoint |
|---|---|---|
| 1 | LIBERO, comparison with ATM | `libero_atm.pth` |
| 2 | LIBERO, comparison with Tra-MoE | `libero_tra-moe.pth` |
| 3 | Kubric | `kubric.pth` |
| 4 | Kubric, out-of-distribution | `kubric.pth` |
| 8 | Physics 101 | `physics101.pth` |
| 9 | Cityscapes | `cityscapes.pth` |

Run all commands in the `src/track-generator` folder. To sample on several GPUs, start one process per GPU with `--shard i --num_shards n`.

#### Setup

1. Set up the environment as above.
2. Activate the environment and download the checkpoints.
   ```bash
   conda activate what-happens-next
   hf download Gabrijel/what-happens-next --local-dir checkpoints
   (cd checkpoints && sha256sum -c SHA256SUMS)
   ```
3. The scripts download DINOv2 on first use. If your GPU nodes have no internet access, download it before (and set `HF_HUB_OFFLINE=1` or pass `--dino <local_path>` on the offline node).
   ```bash
   hf download facebook/dinov2-small --revision ed25f3a31f01632728cabb09d1542f84ab7b0056
   hf download facebook/dinov2-large --revision 47b73eefe95e8d44ec3623f8890bd894b6ea2d6c
   ```
4. Get [whn-trackbench](https://github.com/gboduljak/whn-trackbench), which computes the metrics for Kubric and Physics 101.
   ```bash
   git clone https://github.com/gboduljak/whn-trackbench
   conda env create -f whn-trackbench/envs/whn-score.yml
   ```

#### Tables 1 and 2 (LIBERO)

1. Download the data (235 GB, and the same again unpacked).
   ```bash
   hf download Gabrijel/what-happens-next-libero --repo-type dataset --local-dir data/libero --exclude "tra-moe_libero_90/*"
   for d in data/libero/*_libero_*; do cat $d/*.tar.part* | tar xf - -C data/libero; done
   ```
2. Table 1
   ```bash
   python sample_benchmark_libero.py --split atm --checkpoints checkpoints --data_root data/libero/atm_libero --out samples/libero/atm
   python score_benchmark.py libero --split atm --data_root data/libero/atm_libero --samples samples/libero/atm
   ```
3. Table 2
   ```bash
   python sample_benchmark_libero.py --split tra-moe --checkpoints checkpoints --data_root data/libero/atm_libero --out samples/libero/tra-moe
   python score_benchmark.py libero --split tra-moe --data_root data/libero/atm_libero --samples samples/libero/tra-moe
   ```

The tables show the `k=8` lines.

#### Tables 3 and 4 (Kubric)

1. Download the data (21 GB for each split). `rood` is the out-of-distribution split. Set `HF_HUB_DISABLE_XET=1` so `huggingface-hub==0.35.0` does not hit Hugging Face's per-file Xet read-token API rate limit across 4,096 files per split.
   ```bash
   HF_HUB_DISABLE_XET=1 python whn-trackbench/scripts/download_benchmark.py --out data/kubric
   HF_HUB_DISABLE_XET=1 python whn-trackbench/scripts/download_benchmark.py --split rood --out data/kubric
   ```
2. Sample from the model.
   ```bash
   python sample_benchmark_kubric.py --checkpoints checkpoints --data_root data/kubric --out samples/kubric
   python sample_benchmark_kubric.py --split rood --checkpoints checkpoints --data_root data/kubric --out samples/kubric_ood
   ```
3. Compute the metrics in the `whn-score` environment.
   ```bash
   conda activate whn-score
   # Table 3
   OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 \
       python whn-trackbench/scripts/kubric/score_parallel.py --data_root data/kubric/256x256/train \
       --jobs 16 --threads 2 --whn_time_resampling --output results/table3.json samples/kubric
   # Table 4
   OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 \
       python whn-trackbench/scripts/kubric/score_parallel.py --split rood --data_root data/kubric/256x256/train \
       --jobs 16 --threads 2 --whn_time_resampling --output results/table4.json samples/kubric_ood
   conda deactivate
   ```

The columns of the tables are `FVMD_original_dataset` (FVMD), `FVMD_original_scene` (FVMD (S)), `best_of_k` (Best of K) and `low_rankness` (LRTL).

#### Table 8 (Physics 101)

1. Download the data (23 GB).
   ```bash
   hf download Gabrijel/what-happens-next-physics-101 --repo-type dataset --local-dir data/physics101 --include "validation/*"
   ```
2. Sample from the model.
   ```bash
   python sample_benchmark_physics101.py --noise_gpu quadro_rtx --checkpoints checkpoints --data_root data/physics101 --out samples/physics101
   ```
3. Compute the metrics in the `whn-score` environment. The first command extracts the ground truth tracks from the downloaded data.
   ```bash
   conda activate whn-score
   python whn-trackbench/scripts/download_physics101.py --tars_dir data/physics101 --out data/physics101_bench
   OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=whn-trackbench \
       python -m trackbench.physics101 samples/physics101 --data_root data/physics101_bench --output results/table8.json
   conda deactivate
   ```

The table shows the `one sample` line of the MSE (evaluated over frames 0–24; `Overall` is the unweighted mean across the 5 scenarios over all 1,456 validation views).

#### Table 9 (Cityscapes)

We cannot release the preprocessed data publicly, since the [Cityscapes](https://www.cityscapes-dataset.com/) dataset is gated. To evaluate on Cityscapes, preprocess the 30-frame validation clips (resized to `224 × 448` RGB) into WebDataset shards under `data/cityscapes/validation/*.tar`, where each clip `<clip_id>` (matching the keys in `configs/benchmarks/cityscapes_noise_gpus.json`) contains:

- `<clip_id>.frames.npy` — `(30, 224, 448, 3)` `uint8` RGB frames.
- `<clip_id>.features.npy` — `(N, 513, 1024)` `float32` `facebook/dinov2-large` `last_hidden_state` features (CLS token + `16 × 32` patch tokens; index `0` is frame 0).
- `<clip_id>.trajectories__trajectories.npy` — `(6272, 30, 2)` `float32` dense `56 × 112` grid trajectories in `(x, y)` pixel coordinates on the `448 × 224` frame (flattened row-major).
- `<clip_id>.trajectories__visibility.npy` — `(6272, 30)` `bool` per-point visibility flags.

Then run:

```bash
python sample_benchmark_cityscapes.py --noise_gpu paper --checkpoints checkpoints --data_root data/cityscapes --out samples/cityscapes
python score_benchmark.py cityscapes --data_root data/cityscapes --samples samples/cityscapes
```

#### Expected directory layout

After downloading the checkpoints and datasets and running the unpacking / preprocessing steps above, `src/track-generator/` should contain:

```text
src/track-generator/
├── checkpoints/
│   ├── SHA256SUMS
│   ├── cityscapes.pth
│   ├── kubric.pth
│   ├── kubric_vae.pth
│   ├── libero_atm.pth
│   ├── libero_atm_vae.pth
│   ├── libero_tra-moe.pth
│   ├── libero_tra-moe_vae.pth
│   ├── physics101.pth
│   └── physion.pth
├── whn-trackbench/
└── data/
    ├── libero/
    │   └── atm_libero/
    │       ├── atm/{libero_90,libero_10}/validation/<window>/
    │       │   ├── {agent,gripper}/{frames.npy,tracks.npy,visibility.npy}
    │       │   └── instruction_features__{last_hidden_state,text_embeds}.npy
    │       └── tra-moe/{libero_goal,libero_object,libero_spatial,libero_10}/validation/<window>/
    ├── kubric/
    │   └── 256x256/train/
    │       ├── movi_a_rval_<name>/{<name>_00.png,<name>_00_tracks.npz,...}   # 1,024 sequences
    │       └── movi_a_rood_<name>/{<name>_00.png,<name>_00_tracks.npz,...}   # 1,024 sequences
    ├── physics101/
    │   └── validation/*.tar                                                  # 6 shards (1,456 views)
    ├── physics101_bench/
    │   └── validation/<clip>_{camera,kinect}/                                # extracted by download_physics101.py
    └── cityscapes/
        └── validation/*.tar                                                  # WebDataset shards (see Table 9)
```

#### Notes

All benchmark scripts default to PyTorch's native CUDA RNG (`--noise_gpu native`). Because CUDA `torch.randn` differs across GPU architectures, `sample_benchmark_physics101.py`, `sample_benchmark_cityscapes.py`, and `sample_benchmark_libero.py` also support `--noise_gpu` to emulate another GPU's noise stream:

- **Kubric (Tables 3 and 4):** `sample_benchmark_kubric.py` uses native CUDA RNG (`torch.Generator(device)`), so metrics can vary slightly (~0.1%–0.5%) across GPU types.
- **LIBERO (Tables 1 and 2):** Defaults to native CUDA RNG (~1%–4% variance for `k=8` across GPU types); `--noise_gpu a40` is also supported.
- **Physics 101 (Table 8):** The command above passes `--noise_gpu quadro_rtx` to emulate the paper's GPU noise (reproducing Table 8 within `0.01 px²` on H100); omit `--noise_gpu` to use native CUDA RNG.
- **Cityscapes (Table 9):** The command above passes `--noise_gpu paper` to emulate the per-clip GPUs recorded in `configs/benchmarks/cityscapes_noise_gpus.json`; omit `--noise_gpu` to use native CUDA RNG.

## Acknowledgements

We thank [Latte](https://github.com/Vchitect/Latte) for their code.

## License

This repository is released under the [MIT License](LICENSE). Adapted third-party components (`nn_latte*.py`, based on Latte/DiT, and `cotracker_utils.py`, from CoTracker) retain their respective upstream licenses.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{
boduljak2026what,
title={What Happens Next? Anticipating Future Motion by Generating Point Trajectories},
author={Gabrijel Boduljak and Laurynas Karazija and Iro Laina and Christian Rupprecht and Andrea Vedaldi},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=t1vMYl1yhe}
}
```
