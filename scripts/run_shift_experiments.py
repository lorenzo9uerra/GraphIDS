"""Run the static, known-boundary, and CUSUM-triggered GraphIDS study.

Run with ``uv run --frozen python scripts/run_shift_experiments.py --data-dir DATA``.
Missing reference checkpoints are trained first. Existing checkpoints are checked
against the reference protocol by main.py before any study condition runs.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (24, 42, 123, 456, 789)
# Keep calibration and optimization settings explicit for reproduction
STUDY_OPTIONS = {
    "--monitor_event_false_alarm_rate": "0.01",
    "--monitor_event_horizon_windows": "0",
    "--monitor_bootstrap_replicates": "2000",
    "--monitor_bootstrap_block_windows": "512",
    "--monitor_score_gate_quantile": "0.995",
    "--monitor_statistic": "q95",
    "--monitor_window_size": "128",
    "--monitor_min_likely_benign_fraction": "0.80",
    "--monitor_max_anomaly_rate": "0",
    "--monitor_cusum_kappa": "0.75",
    "--monitor_cusum_max_skipped_windows": "0",
    "--shift_adaptation_min_samples": "4096",
    "--shift_adaptation_max_samples": "100000",
    "--shift_adaptation_max_steps": "20",
    "--shift_adaptation_learning_rate": "0.00003",
    "--shift_adaptation_weight_decay": "0",
    "--shift_adaptation_grad_clip": "1.0",
}


def experiment_commands(
    seed: int,
    *,
    data_dir: Path,
    output_dir: Path,
    checkpoint_dir: Path,
) -> list[tuple[str, list[str]]]:
    checkpoint = checkpoint_dir / f"cusum_shift_controlled_v10_data42_seed{seed}.ckpt"
    output = output_dir / "data_seed_42" / f"model_seed_{seed}"
    base = [
        sys.executable,
        str(ROOT / "main.py"),
        "--config",
        str(ROOT / "configs/NF-CSE-CIC-IDS2018-v3.yaml"),
        "--data_dir",
        str(data_dir),
        "--seed",
        str(seed),
        "--dataset_seed",
        "42",
        "--checkpoint",
        str(checkpoint),
        "--split_mode",
        "temporal_shift_aware",
        "--distribution_segment",
        "pre_shift",
        "--enable_shift_protocol",
        "--shift_num_workers",
        "0",
    ]
    study_args = []
    for option, value in STUDY_OPTIONS.items():
        study_args.extend([option, value])
    commands = []
    if not checkpoint.is_file():
        commands.append(
            ("reference", [*base, "--shift_output_dir", str(output / "reference")])
        )
    for condition in ("static", "known_boundary", "cusum"):
        commands.append(
            (
                condition,
                [
                    *base,
                    "--test",
                    "--shift_output_dir",
                    str(output / condition),
                    *study_args,
                    "--shift_condition",
                    condition,
                ],
            )
        )
    return commands


def run_suite(args: argparse.Namespace) -> None:
    for seed in dict.fromkeys(args.seeds):
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = str(seed)
        environment["WANDB_MODE"] = "offline"
        environment.setdefault(
            "OMP_NUM_THREADS", environment.get("SLURM_CPUS_PER_TASK", "8")
        )
        commands = experiment_commands(
            seed,
            data_dir=args.data_dir.resolve(),
            output_dir=args.output_dir.resolve(),
            checkpoint_dir=args.checkpoint_dir.resolve(),
        )
        for condition, command in commands:
            print(f"Seed {seed}, {condition}: {shlex.join(command)}", flush=True)
            if not args.dry_run:
                subprocess.run(command, cwd=ROOT, env=environment, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/cusum_shift_all_trusted"
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--dry-run", action="store_true")
    run_suite(parser.parse_args())


if __name__ == "__main__":
    main()
