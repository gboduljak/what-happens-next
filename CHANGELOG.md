# Changelog

## v2.0.0

### Added
- **Benchmark reproduction pipeline:** Added multi-GPU sampling and evaluation scripts (`sample_benchmark_*.py`, `score_benchmark.py`) with optional GPU RNG emulation (`gpu_noise.py`) for Tables 1–4, 8, and 9.
- **Environment specification:** Added pinned Conda environment file (`src/track-generator/environment.yml`).
- **Reproduction documentation:** Expanded `README.md` with step-by-step instructions to reproduce main paper tables, including checkpoint verification and `whn-trackbench` setup.

### Changed
- **Cleaned up & simplified checkpoints:** Removed optimizer state and training metadata from released checkpoints for faster download, and standardized configs, demo notebooks, and benchmark scripts to load them directly from `checkpoints/`.
- **Path sanitization:** Replaced hardcoded cluster paths with generic placeholders and Hugging Face Hub model IDs across scripts and configs.
- **Git hygiene:** Updated `.gitignore` to ignore generated `samples/` and `whn-trackbench/` while keeping YAML configs and `environment.yml` tracked.

### Fixed
- **Demo notebooks & links:** Fixed hardcoded GPU device indices and imports in demo notebooks, and corrected the demo dataset URL in `README.md`.
- **Kubric dataset download:** Added `HF_HUB_DISABLE_XET=1` to Kubric download commands in `README.md` to avoid Hugging Face API rate limits.
- **Model bug fix:** Fixed `VAEOutput` field naming in `nn_latte_vae.py`.

### Removed
- Removed unused files (such as unused helper modules and configs).

## v1.0.0
- Initial code release.
