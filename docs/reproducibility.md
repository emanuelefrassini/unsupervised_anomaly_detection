# Reproducibility and code audit

This document compares the **public repository at the time of this documentation update** against Frassini *et al.*, *Minimally Invasive Therapy & Allied Technologies* (2026), DOI [10.1080/13645706.2026.2705585](https://doi.org/10.1080/13645706.2026.2705585).

## What the paper reports

- **Data:** 191 coronary angiography procedures; 134 normal and 57 with an additional catheter exchange. The recordings/poses are not distributed in this repository.
- **Temporal segmentation:** 10-second clips.
- **Feature extraction:** 512-dimensional pose features from PoseConv3D and 2048-dimensional RGB video features from a 3D CNN backbone.
- **Paper's temporal model:** separate modality-specific LSTM encoders, fusion of their final hidden states, Gaussian latent representation, and LSTM decoder.
- **Training:** reconstruct normal procedures with a VAE reconstruction objective plus beta-weighted KL divergence.
- **Thresholding:** choose a reconstruction-error cutoff by maximizing F1 on a separate **labeled calibration set**; assess performance on a separate test set.
- **Reported multimodal performance:** F1 0.83, AUC-ROC 0.88, AUC-PR 0.90.

These are **published results**, not values recomputed by the repository's CI or synthetic smoke test.

## Main code entry points

The legacy research scripts depend on a particular folder layout and historical dependencies, but their workspace location is now configurable:

1. `videos_chunks.py` uses FFmpeg and ffprobe from `PATH` (or explicit executable overrides) to segment `.mkv` videos.
2. `convert_all_json_to_pyskl_10sclip.py` converts pose-estimation JSON into PySKL clip annotations.
3. `create_conf_files.py` and `create_conf_files_videos.py` generate PySKL config files with runtime-configured data paths.
4. `test.py` is a feature-extraction/inference script built on older MMCV/PySKL APIs; its name does **not** mean it is an automated test.
5. `concatenate_pose_rgb.py` concatenates feature vectors from two streams for each clip.
6. `VAE_reproducible_improved.py` loads serialized feature sequences and phase annotations; defines the single-stream VAE, train/validation/calibration/test splits, threshold selection, and scoring/plots.

## Local workspace paths

The seven historical video, pose and feature-extraction scripts use `CAG_WORK_ROOT` to locate the authorized research workspace. When unset, they use `data/` relative to the working directory. That folder is ignored by Git and is not included in this repository. For example:

```bash
export CAG_WORK_ROOT="/path/to/authorized/research-workspace"
# Optional if the executables are not on PATH:
export CAG_FFMPEG="/path/to/ffmpeg"
export CAG_FFPROBE="/path/to/ffprobe"
```

The existing folder names under that root are preserved (`Videos`, `Videos_10s`, `Videos_10s_processed`, `Stick Figures`, and `Output`). Run scripts from the repository root, and provide only datasets and checkpoints you are authorized to use. The main `VAE_reproducible_improved.py` continues to use its separate `CAG_NORMAL_FEATURES`, `CAG_NORMAL_ANNOTATIONS`, `CAG_ANOMALY_FEATURES`, `CAG_ANOMALY_ANNOTATIONS`, and `CAG_RUNS_DIR` settings.

The final research training script expects feature files (`.pkl`) and phase-annotation CSV files with matching base names, using a `Phase` column containing `A` and `M` markers. It pads or truncates to `Config.seq_len` (default 574) and assumes a per-clip feature dimension of `Config.feature_dim` (default 2048). Use only verified, authorized inputs.

## Installing and running the lightweight smoke test

Run from the repository root, without the PySKL feature-extraction stack:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-vae.txt
python scripts/smoke_vae.py
```

The smoke test checks shape consistency, a finite forward/loss/backward pass and elementary synthetic threshold calibration. It **does not** load clinical files, perform a full training experiment, or certify the published metrics. It may take some time to install CPU/GPU PyTorch wheels, depending on your platform.

## Optional compatibility patch for the existing single-stream script

Run from the repository root:

```bash
python scripts/patch_legacy_vae.py --check
python scripts/patch_legacy_vae.py --apply
```

The patch saves a `.bak` copy, makes the VAE paths configurable with environment variables (`CAG_NORMAL_FEATURES`, `CAG_NORMAL_ANNOTATIONS`, `CAG_ANOMALY_FEATURES`, `CAG_ANOMALY_ANNOTATIONS`, `CAG_RUNS_DIR`), allows `CAG_MODE=search|reproduce` and `CAG_SESSION` for historical entry points, fixes the `repeat_last` padding typo, and removes the unsupported scheduler `verbose` parameter. **It does not address the scaler leakage or implement the paper's two-stream architecture.** Apply only after reviewing `git diff`. It is not required for the smoke test.

Do **not** publish clinical file paths, real raw/derived datasets or private checkpoints. `git status` should be inspected carefully before every push.

## Licensing and attribution

The **published paper** is CC BY 4.0. This is a publication license, **not a blanket software license**. The `pyskl/` directory is an external git submodule with its own license; `test.py` contains OpenMMLab notices. If this repository is to be openly licensed, determine which files are original and which are adapted from external work before choosing and adding a repository software license.

## Reference

Frassini, E., Butler, R. M., Hendriks, B. H. W., van der Elst, M., & van den Dobbelsteen, J. J. (2026). *Unsupervised multi-modal variational autoencoder for anomaly detection in coronary angiography*. **Minimally Invasive Therapy & Allied Technologies**. https://doi.org/10.1080/13645706.2026.2705585
