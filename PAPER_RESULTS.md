# Paper-to-Code and Paper-to-Result Map

This map identifies the primary implementation and compact evidence for each reported result. All learned values cited by the final manuscript come from prespecified final training iterates.

| Paper item | Experiment or claim | Primary scripts | Included evidence |
|---|---|---|---|
| Figure 1 and supplementary trajectory | Layer-by-layer reconstruction versus no-prior amplitude flow | `render_teaser_trajectory.py`, `plot_teaser_curve.py` | `results/tpanels_0054/trajectory.csv` |
| Table 1 | Main frozen-test comparison across acquisition budgets | `eval_fresh_scenes.py`, `modify_eval.py` | `results/fresh_scenes_eval.csv`, `results/sp_lowdim_coupled/eval_final_with_baseline_aftv003.csv` |
| Table 2 | Correct physics, recurrent controls, post-processor, and physics-only control | `modify_train.py`, `modify_eval.py`, `eval_fresh_scenes.py` | `results/fresh_scenes_eval.csv`, `results/sp_lowdim_coupled/eval_final_with_physics.csv`, `results/d2b_sp_physics_only/eval_final.csv` |
| Qualitative figure | Stokes intensity, DoLP, and AoLP reconstructions | `render_qualitative.py`, `render_qualitative_panels.py` | Regenerated from dataset and final checkpoints; images omitted from the compact archive |
| Table 3 | Zernike and Gaussian low-pass phase-family comparison | `run_phase_complexity.py`, `run_ensemble_dim.py`, `plot_ensemble_dim_final.py` | `results/phase_complexity/`, `results/ensemble_dim_formal_20260617_bw006/` |
| Table 4 | Phase-family by phase-RMS `2 x 2` control | `modify_train.py`, `modify_eval.py`, `aggregate_phase_std_2x2.py` | `results/phase_std_2x2.csv`, `results/d2c_random_bw006_std2/`, `results/d2c_zernike_n64_stdpi/` |
| Table 5 | Coupled versus fully decoupled sensing | `modify_train.py --decouple_sensing`, `eval_fresh_scenes.py` | `results/c2_decoupled_final.csv`, `results/c2_decouple_sensing_eval_final.csv`, `results/fresh_scenes_eval.csv` |
| Supplement Table S1 | Per-scene frozen-test metrics and sign test | `eval_fresh_scenes.py`, `eval_per_scene.py` | `results/fresh_scenes_per_scene.csv`, `results/per_scene_final_aftv003.csv` |
| Supplement Table S2 | Expanded metrics and validation spread | `modify_eval.py`, `eval_bootstrap.py` | `results/sp_lowdim_coupled/eval_final_with_baseline_aftv003.csv`, `results/bootstrap_final_aftv003.csv` |
| Supplement Table S3 | Random-phase bandwidth sweep | `run_ensemble_dim.py` | `results/ensemble_dim_formal_20260617_bw006/ensemble_dim.csv` and each `eval_final.csv` |
| Supplement Table S4 | Two paired training-seed repeats | `run_phase_multiseed.py`, `modify_train.py` | `results/d2a_phase_multiseed/stage_manifest.csv` and per-seed `train_log.csv` |
| Supplement Table S5 | Component-wise Stokes error | `eval_component_stokes.py` | `results/component_stokes_final.csv` |
| Supplement Table S6 | Final-iterate checkpoint audit | `compare_final_vs_best.py`, `extract_final_ckpt.py` | paired `eval.csv` and `eval_final.csv` files under phase/coupling result directories |
| Figure 3 (no-prior diagnostic) | Objective and sRMSE versus iteration/step size | `noprior_diag.py` | `results/noprior_diag.csv` |
| AF-TV validation tuning | Frozen baseline hyperparameters `(w,K)=(0.03,200)` | `tune_aftv_val.py` | `results/aftv_tune_val.csv` |

## Naming note

The implementation function `core.baselines.pnp_tv` and the historical CSV method label `pnp-tv` denote the AF-TV baseline described in the paper. It is not a generic learned plug-and-play denoiser: it alternates amplitude-flow updates with a total-variation proximal update.

## Result provenance

Configuration JSON files record architecture, optimization, phase-family, seed, and output settings. Training logs record progress metrics and runtime. Absolute machine paths, process IDs, scheduler launch files, and large binary checkpoints are deliberately excluded because they are neither required to audit the numbers nor appropriate for a portable research artifact.
