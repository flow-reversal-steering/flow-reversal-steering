"""
Report statistics from data saved by eval_action_noise_variability.py.

Usage:
  python -m dsrl_pi0.examples.report_action_noise_variability --data_path /path/to/action_noise_variability_all_actions.npz
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np


def standard_normal_log_density_1d(x: np.ndarray) -> np.ndarray:
    """Log probability density under N(0, 1) for each element. x: (...,), returns same shape."""
    return (-0.5 * np.log(2 * np.pi) - 0.5 * x * x).astype(np.float64)


def main():
    parser = argparse.ArgumentParser(
        description="Report stats from action_noise_variability_all_actions.npz"
    )
    parser.add_argument(
        "data_path",
        type=str,
        help="Path to action_noise_variability_all_actions.npz (saved by eval_action_noise_variability.py)",
    )
    args = parser.parse_args()
    path = Path(args.data_path)
    if not path.is_file():
        print(f"Error: not a file: {path}", file=sys.stderr)
        return 1

    data = np.load(path, allow_pickle=False)
    if "noise_seeds" not in data.files:
        print("Error: expected 'noise_seeds' in npz (use the all_actions npz from eval_action_noise_variability.py)", file=sys.stderr)
        return 1

    # ---- Noise seeds and log density ----
    noise_seeds = data["noise_seeds"]  # (n_seeds, 1, 32)
    n_seeds = noise_seeds.shape[0]
    noise_seeds_flat = noise_seeds.reshape(n_seeds, -1)  # (n_seeds, 32)

    if "noise_seeds_log_density" in data:
        joint_log_density = np.asarray(data["noise_seeds_log_density"])  # (n_seeds,)
    else:
        d = noise_seeds_flat.shape[-1]
        joint_log_density = (
            -0.5 * d * np.log(2 * np.pi)
            - 0.5 * np.sum(noise_seeds_flat * noise_seeds_flat, axis=-1)
        ).astype(np.float64)

    print("=" * 60)
    print("NOISE SEEDS: avg log prob density (under N(0,1)) per dimension")
    print("=" * 60)
    for seed_idx in range(n_seeds):
        x = noise_seeds_flat[seed_idx]  # (32,)
        per_dim_log_density = standard_normal_log_density_1d(x)  # (32,)
        avg_per_dim = float(np.mean(per_dim_log_density))
        print(f"  seed {seed_idx}: avg_log_density_per_dim = {avg_per_dim:.6f}  (joint_32d = {float(joint_log_density[seed_idx]):.4f})")
        # Optionally print all 32 dims on one line
        print(f"           per_dim: {np.array2string(per_dim_log_density, precision=4, separator=', ')}")

    # ---- Splits: keys like 18_success_step0_same, 18_success_step0_pert ----
    split_pert_pattern = re.compile(r"^(\d+)_(success|fail)_step(\d+)_(same|pert)$")
    action_keys = [
        k for k in data.files
        if k not in ("noise_seeds", "noise_seeds_log_density", "noise_seeds_density")
        and split_pert_pattern.match(k)
    ]
    action_keys.sort()

    print("\n" + "=" * 60)
    print("6D ACTION (drop gripper): centroid and mean squared distance per seed; mean MSD across seeds")
    print("=" * 60)

    for key in action_keys:
        arr = np.asarray(data[key])  # (n_seeds, n_samples, action_dim)
        if arr.ndim != 3:
            continue
        n_seeds_a, n_samples, action_dim = arr.shape
        if action_dim < 7:
            print(f"  {key}: action_dim={action_dim}, skipping (need >= 7 for 6D+gripper)")
            continue
        actions_6d = arr[:, :, :6].astype(np.float64)  # (n_seeds, n_samples, 6)

        # Per seed: centroid and mean squared distance to centroid
        centroid = np.mean(actions_6d, axis=1)  # (n_seeds, 6)
        diff = actions_6d - centroid[:, np.newaxis, :]  # (n_seeds, n_samples, 6)
        sq_dist = np.sum(diff * diff, axis=-1)  # (n_seeds, n_samples)
        msd_per_seed = np.mean(sq_dist, axis=1)  # (n_seeds,)
        mean_msd_across_seeds = float(np.mean(msd_per_seed))

        print(f"\n  --- {key} ---")
        print(f"  Per-seed centroid (6D) and mean squared dist to centroid:")
        for si in range(n_seeds_a):
            print(f"    seed {si}: centroid = {centroid[si]}, MSD = {msd_per_seed[si]:.8f}")
        print(f"  Across all seeds: mean squared distance to (each seed's) centroid = {mean_msd_across_seeds:.8f}")

    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
