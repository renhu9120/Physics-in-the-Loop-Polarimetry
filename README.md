# Physics-in-the-Loop Unrolling for Polarimetric Reconstruction from Phaseless Vectorial Measurements

**Ren Hu, Yujiu Yang, and Chu Luo** · AAAI-27 Main Technical Track

This repository contains the implementation and experimental results accompanying our paper. We reconstruct polarization maps from a small number of coded diffraction patterns. A fixed unit-quaternion mask mixes the two components of a Jones field before amplitude detection. At each of eight unrolled layers, the solver uses the known sensing operator to update the field and a shared real-valued U-Net to correct the estimate.

We evaluate the reconstructed field through its Stokes parameters, degree of linear polarization (DoLP), and angle of linear polarization (AoLP). The benchmark uses the polarized component of measured Princeton Stokes scenes, with simulated coherent phase and coded diffraction measurements.

## Supplementary material

The supplement gives the mask and adjoint formulas, the experimental protocol, and extended results. [Read the supplementary material (PDF)](https://github.com/renhu9120/Physics-in-the-Loop-Polarimetry/blob/57b71803ee1c53fdb7a019314de2eaed8b022b38/Supplement.pdf)

## Results

With eight coded patterns, the unrolled solver achieves a relative Stokes RMSE of **0.066** on ten held-out scenes, compared with **0.209** for TV-regularized amplitude flow (AF-TV) and **0.767** for a matched single-pass U-Net. The unrolled solver has lower error than AF-TV on each of the ten scenes. These values are averaged over three noise levels. [Aggregate results](results/fresh_scenes_eval.csv) · [Per-scene results](results/fresh_scenes_per_scene.csv)

The experiments also examine how reconstruction changes when the sensing operator is mismatched, the coherent phase distribution changes, or the two polarization channels are measured independently. The result map identifies the scripts and numerical outputs for each comparison. [Paper-to-result map](PAPER_RESULTS.md)

## Getting started

Use Python 3.10 or later. For GPU training, install a PyTorch build compatible with your CUDA environment. From the repository root, install the dependencies and run two checks:

```bash
python -m pip install -r requirements.txt
python -B core/spdata.py
python -B scripts/run_ensemble_dim.py --smoke
```

The first check converts polarized Stokes data to a Jones field and back. The second checks phase-ensemble generation and spectral entropy. Both run without downloading the dataset or training a model.

## Data and reproduction

The data guide explains how to obtain the external Princeton dataset and prepare the fixed training, validation, and test splits. To regenerate model weights, follow the training and evaluation commands in the reproducibility guide. The reported main training run used one NVIDIA A10 GPU with 24 GB of memory. The archived numerical results can be inspected directly. [Data and splits](DATA.md) · [Reproducibility guide](REPRODUCIBILITY.md)

| Directory | Contents |
|---|---|
| [core/](core/) | Sensing and adjoint operators, polarization metrics, unrolled network, and baselines |
| [scripts/](scripts/) | Training, evaluation, controlled experiments, and figure generation |
| [data_manifests/](data_manifests/) | Scene identifiers, split-selection protocol, and dataset integrity records |
| [results/](results/) | Numerical results, run configurations, and training logs |

The paper reports results from the prespecified final training iterate. Historical CSV entries labeled `pnp-tv` refer to AF-TV. The final version of Figure 3 uses the archived trajectories with updated plot styling. [Figure 3 data](results/noprior_diag.csv)

## License

The code is distributed under the MIT License. The Princeton dataset is distributed separately under its own terms. [Code license](LICENSE) · [Dataset information](DATA.md)
