# Dataset and Split Protocol

## Source dataset

The semi-synthetic benchmark uses the green channel of the trichromatic Stokes measurements from:

Y. Jeon, E. Choi, Y. Kim, Y. Moon, K. Omer, F. Heide, and S.-H. Baek, "Spectral and Polarization Vision: Spectro-polarimetric Real-world Dataset," CVPR 2024, pp. 22098-22108. DOI: `10.1109/CVPR52733.2024.02086`.

The dataset is available from the authors' public distribution at `https://huggingface.co/datasets/jyj7913/spectro-polarimetric`. Consult that page for the current access and license terms. The source data are not included in this archive because the frozen formal-test subset alone is about 2.3 GB.

## Expected layout

Place the selected `.npy` Stokes scenes as follows:

```text
dataset/
  train/
    0003.npy ... 0052.npy
  validation/
    0053.npy ... 0062.npy
  test/
    0202.npy 0369.npy 0371.npy 0432.npy 0450.npy
    0968.npy 1410.npy 1742.npy 1750.npy 1758.npy
```

The loader searches recursively, so additional subdirectories are permitted. Each trichromatic scene is expected to have shape `(H, W, 4, 3)` with four Stokes components and three color channels. Paper experiments use `--sp_channel 1`.

## Split construction

- Training: 50 scene-disjoint samples, IDs `0003` through `0052`.
- Validation: 10 scene-disjoint samples, IDs `0053` through `0062`. These scenes were used for training monitoring and baseline hyperparameter selection.
- Frozen test: 10 further scene-disjoint samples selected by the preregistered metadata-and-hash rule in `data_manifests/selection_frozen.json`.

The formal test IDs are `1750`, `0432`, `0371`, `1410`, `0369`, `1742`, `0968`, `1758`, `0202`, and `0450`. Ordered replacements `1745` and `1378` are permitted only for objective file or integrity failure, never based on reconstruction quality.

`data_manifests/SHA256SUMS.csv` and `data_manifests/validation_report.json` record expected hashes, dimensions, data types, finite-value checks, and mask metadata. `data_manifests/labeling_trichromatic.csv` is the source metadata snapshot used by the deterministic selection rule.

## Jones-surrogate construction

The source provides Stokes fields, not coherent Jones fields. `core/spdata.py` constructs a fully polarized Jones surrogate that reproduces `(P,S1,S2,S3)`, where `P = sqrt(S1^2 + S2^2 + S3^2)`. The unpolarized residual `S0-P` is excluded. A synthetic common phase is then applied according to the requested phase family.

Consequently, the benchmark retains real scene and polarization structure but simulates coherent phase and all measurements. It must not be interpreted as evaluation on real coherent coded-diffraction acquisitions.

## Sampling during training and evaluation

Training draws random `96 x 96` patches, samples `L` uniformly from 6 through 10, and samples normalized Gaussian amplitude noise from `[0.02, 0.10]`. Evaluation uses `L` in `{4,6,8,12,16}` and noise levels in `{0,0.05,0.1}` unless a control specifies a smaller grid.

In `eval_fresh_scenes.py`, crop selection is deterministic for each scene and noise-level seed. The eight crops used at different noise levels are not asserted to be spatially identical across noise levels.
