"""
Load task18 noise-interpolation npz, find the two 6D action axes (excluding gripper)
with largest variance, and print x, ax1, ax2 for x=0 to x=1.

Usage:
  python -m dsrl_pi0.examples.report_task18_interpolation_axes /path/to/task18_noise_interpolation.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

METADATA_KEYS = {"seed1", "seed2", "task_id"}


def main():
    parser = argparse.ArgumentParser(
        description="Report x, ax1, ax2 for task18 interpolation npz (axes = max variance, excl. gripper)"
    )
    parser.add_argument("npz_path", type=str, help="Path to task18_noise_interpolation.npz")
    args = parser.parse_args()

    path = Path(args.npz_path)
    if not path.is_file():
        print(f"Error: not a file: {path}", file=sys.stderr)
        return 1

    data = np.load(path, allow_pickle=False)
    x_keys = [k for k in data.files if k not in METADATA_KEYS]
    # Sort numerically (e.g. "0.00", "0.01", ..., "1.00")
    x_keys.sort(key=lambda s: float(s))

    if not x_keys:
        print("Error: no x keys found in npz.", file=sys.stderr)
        return 1

    actions = np.stack([data[k] for k in x_keys])  # (n_x, action_dim)
    # Exclude last axis (gripper); use first 6 only
    actions_6d = actions[:, :6].astype(np.float64)  # (n_x, 6)
    n_x, n_dims = actions_6d.shape

    # Variance per axis (over x)
    var_per_axis = np.var(actions_6d, axis=0)  # (6,)
    # Indices of two axes with largest variance
    top2_idx = np.argsort(var_per_axis)[-2:][::-1]  # [ax1_idx, ax2_idx]
    ax1_idx, ax2_idx = int(top2_idx[0]), int(top2_idx[1])
    print(f"# Axes with largest variance (excluding gripper): dim {ax1_idx} (var={var_per_axis[ax1_idx]:.6f}), dim {ax2_idx} (var={var_per_axis[ax2_idx]:.6f})", file=sys.stderr)
    print("x\tax1\tax2")

    for i, key in enumerate(x_keys):
        x = float(key)
        ax1 = float(actions_6d[i, ax1_idx])
        ax2 = float(actions_6d[i, ax2_idx])
        print(f"{x:.2f}\t{ax1}\t{ax2}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
