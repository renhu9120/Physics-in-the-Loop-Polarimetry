# Reproducibility Guide

## Scope

The archive supports three levels of review:

1. Source inspection and self-contained mathematical smoke checks.
2. Numerical inspection of the compact CSV/JSON evidence used in the paper.
3. Full GPU retraining and evaluation after the external dataset is downloaded.

Large `.pt` checkpoints and multi-gigabyte `.npy` scenes are excluded from the release archive. This keeps the artifact small while preserving scripts, configurations, seeds, manifests, training traces, and final aggregate/per-scene metrics.

## Software and hardware

- Python 3.10+
- PyTorch 2.0+
- NumPy 1.23+
- Pillow 9.0+
- SciPy 1.9+, Matplotlib 3.5+, and scikit-image 0.19+ for analysis and baselines
- One CUDA GPU is recommended; the reported full runs used an NVIDIA A10 24 GB GPU

The implementation uses PyTorch `float32` for the formal neural experiments and `float64` in selected mathematical diagnostic scripts. Automatic mixed precision is enabled only when `--amp` is passed.

## Determinism and random variation

Entry points expose `--seed`; Python/NumPy and PyTorch seeds are set by the training and evaluation scripts. The formal main model uses seed 0. The phase-family repeat study uses seeds 1 and 2 in addition to the original run. CUDA kernels can still exhibit platform-dependent floating-point variation; exact bitwise equality across GPU models and PyTorch releases is not guaranteed.

## Final-iterate protocol

`scripts/modify_train.py` saves:

- `ckpt.pt`: resumable optimizer/scheduler/model state;
- `best.pt`: diagnostic validation-best state;
- `final.pt`: state at the prespecified final iteration.

All final paper comparisons use `final.pt`. If working with an older run that contains only `ckpt.pt`, use:

```bash
python -B scripts/extract_final_ckpt.py --help
```

## Main model

```bash
python -B scripts/modify_train.py --data_mode spdataset --sp_root dataset/train --sp_eval_root dataset/validation --sp_channel 1 --sp_phase lowdim --T 8 --base 64 --unet_depth 3 --kinit 40 --batch 16 --patch 96 --iters 30000 --lr 0.0002 --lr_floor_frac 0.1 --lmin 6 --lmax 10 --noise_max 0.1 --lam_s 1.0 --lam_b 0.5 --lam_j 0.0 --eval_Ls 4,6,8,12 --eval_every 1000 --ckpt_every 1000 --print_every 200 --amp --seed 0 --out results/sp_lowdim_coupled
```

## Final test battery

The full battery also expects final checkpoints for the post-processor and physics/coupling controls. Missing optional control checkpoints are skipped by `eval_fresh_scenes.py`.

```bash
python -B scripts/eval_fresh_scenes.py --sp_test dataset/test --sp_channel 1 --ckpt results/sp_lowdim_coupled/final.pt --ckpt_postproc results/sp_postproc_lowdim/final.pt --ckpt_physnone results/sp_phys_none/final.pt --ckpt_physwrong results/sp_phys_wrong/final.pt --ckpt_decoupled results/sp_decouple_sensing/final.pt --ckpt_physonly results/d2b_sp_physics_only/final.pt --base 64 --T 8 --unet_depth 3 --kinit 40 --patch 96 --ncrop 8 --noises 0,0.05,0.1 --Ls 4,6,8,12,16 --Ls_decoupled 4,6,8,12 --aftv_w 0.03 --aftv_K 200 --np_step 1.0 --np_iters 400 --seed 2024 --out results/fresh_scenes_eval.csv --out_per_scene results/fresh_scenes_per_scene.csv
```

## Phase-family experiments

Zernike sweep:

```bash
python -B scripts/run_phase_complexity.py --data_mode spdataset --sp_root dataset/train --sp_eval_root dataset/validation --sp_channel 1 --nmodes 1,2,3,5,8,16,32,64 --iters_per_k 8000 --base 64 --batch 16 --patch 96 --eval_Ls 4,6,8 --nimg 64 --amp --out results/phase_complexity
```

Random-bandwidth and matched-entropy comparison:

```bash
python -B scripts/run_ensemble_dim.py --data_mode spdataset --sp_root dataset/train --sp_eval_root dataset/validation --sp_channel 1 --bw_list 0.03,0.06,0.10,0.20 --zernike_hi 200 --iters_per_pt 8000 --base 64 --batch 16 --patch 96 --eval_Ls 4,6,8 --nimg 64 --amp --zernike_csv results/phase_complexity/phase_complexity.csv --out results/ensemble_dim_formal_20260617_bw006
```

The phase-RMS `2 x 2` controls use the same training entry point with `--sp_phase` set to `zernike` or `random` and `--sp_phase_std` set to `2.0` or `3.141592653589793`. The exact completed-run configurations are included under the corresponding result directories.

Paired-seed robustness runs can be launched with:

```bash
python -B scripts/run_phase_multiseed.py --train_root dataset/train --validation_root dataset/validation --out results/d2a_phase_multiseed
```

## Coupling and component controls

Use `--decouple_sensing` with `modify_train.py` for diagonal masks plus axis-aligned analyzers. Use `--freeze_alpha` for the physics-only control. Component-wise Stokes evaluation is provided by:

```bash
python -B scripts/eval_component_stokes.py --ckpt results/sp_lowdim_coupled/final.pt --ckpt_decouple results/sp_decouple_sensing/final.pt --sp_test dataset/validation --out results/component_stokes_final.csv
```

## Expected runtime

On the reported A10 GPU, the 30,000-iteration main model takes approximately one to two days. Each 8,000-iteration phase-family model takes several hours. Runtime depends strongly on GPU, CUDA/PyTorch version, batch size, and evaluation frequency. Scripts print iteration, elapsed time, and an ETA during long runs.

## Verification policy

Do not tune on `dataset/test`. A successful rerun should reproduce the qualitative ranking and close numerical agreement, allowing for platform-dependent floating-point variation. The included CSV files are the authoritative values used for the paper tables.
