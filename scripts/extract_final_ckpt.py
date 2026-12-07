"""Extract a final model state from one or more resumable training checkpoints."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


DEFAULT_RUNS = [
    "sp_lowdim_coupled",
    "sp_postproc_lowdim",
    "sp_phys_none",
    "sp_phys_wrong",
    "sp_decouple_sensing",
    "phase_complexity/k1",
    "phase_complexity/k5",
    "phase_complexity/k16",
    "phase_complexity/k64",
    "ensemble_dim_formal_20260617_bw006/zernike_n200",
    "ensemble_dim_formal_20260617_bw006/random_bw0.03",
    "ensemble_dim_formal_20260617_bw006/random_bw0.06",
    "ensemble_dim_formal_20260617_bw006/random_bw0.1",
    "ensemble_dim_formal_20260617_bw006/random_bw0.2",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", type=Path, default=Path("results"))
    parser.add_argument(
        "--run",
        action="append",
        help="run directory relative to results_root; repeat for multiple runs",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    runs = args.run or DEFAULT_RUNS
    missing = []
    extracted = 0
    for run in runs:
        run_dir = args.results_root / run
        checkpoint = run_dir / "ckpt.pt"
        output = run_dir / "final.pt"
        if not checkpoint.is_file():
            missing.append(checkpoint)
            print(f"[skip] missing {checkpoint}", flush=True)
            continue
        if output.exists() and not args.overwrite:
            print(f"[skip] {output} already exists (use --overwrite to replace)", flush=True)
            continue

        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if "net" not in state or "it" not in state:
            raise ValueError(f"Unexpected checkpoint format: {checkpoint}")
        torch.save(state["net"], output)
        extracted += 1
        print(f"[extract] {run}: iteration={state['it']} -> {output}", flush=True)

    print(f"[done] extracted={extracted} missing={len(missing)}", flush=True)


if __name__ == "__main__":
    main()
