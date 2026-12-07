"""Run the paired-seed phase-family robustness experiment.

The experiment trains Zernike(n=64, RMS=2) and Gaussian low-pass
(bandwidth=0.06, RMS=2) models with seeds 1 and 2. Each run uses the same
architecture and optimization protocol as the phase-family study.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_root", type=Path, required=True)
    parser.add_argument("--validation_root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/d2a_phase_multiseed"))
    parser.add_argument("--iters", type=int, default=8000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no_amp", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    trainer = root / "scripts" / "modify_train.py"
    stages = [
        ("zernike_n64_std2_seed1", "zernike", 1),
        ("random_bw006_std2_seed1", "random", 1),
        ("zernike_n64_std2_seed2", "zernike", 2),
        ("random_bw006_std2_seed2", "random", 2),
    ]

    total_start = time.perf_counter()
    for index, (name, family, seed) in enumerate(stages, start=1):
        output = args.out / name
        command = [
            sys.executable,
            str(trainer),
            "--data_mode", "spdataset",
            "--sp_root", str(args.train_root),
            "--sp_eval_root", str(args.validation_root),
            "--sp_channel", "1",
            "--sp_phase", family,
            "--sp_phase_std", "2.0",
            "--phase_nmodes", "64",
            "--sp_phase_bw", "0.06",
            "--T", "8",
            "--base", "64",
            "--unet_depth", "3",
            "--kinit", "40",
            "--batch", "16",
            "--patch", "96",
            "--iters", str(args.iters),
            "--lr", "0.0002",
            "--lr_floor_frac", "0.1",
            "--lmin", "6",
            "--lmax", "10",
            "--noise_max", "0.1",
            "--lam_s", "1.0",
            "--lam_b", "0.5",
            "--lam_j", "0.0",
            "--eval_Ls", "4,6,8",
            "--eval_noise", "0.1",
            "--eval_every", "1000",
            "--ckpt_every", "1000",
            "--print_every", "200",
            "--seed", str(seed),
            "--out", str(output),
        ]
        if args.resume:
            command.append("--resume")
        if not args.no_amp:
            command.append("--amp")

        stage_start = time.perf_counter()
        print(f"[multiseed] stage {index}/{len(stages)}: {name}", flush=True)
        subprocess.run(command, cwd=root, check=True)
        elapsed = time.perf_counter() - stage_start
        total = time.perf_counter() - total_start
        print(f"[multiseed] completed {name} in {elapsed / 3600:.2f} h; "
              f"total {total / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
