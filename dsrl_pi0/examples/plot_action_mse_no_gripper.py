"""
Plot MSE matrix from action_mse_analysis.npz, excluding the last (gripper) action dimension.

Loads centroids from the npz, recomputes MSE over dimensions [0:-1] only, and draws one heatmap
per task. Axes: x = T, y = T+K; heat = MSE(a[T], a[T+K]) over non-gripper dims.

Usage:
  python -m dsrl_pi0.examples.plot_action_mse_no_gripper \\
    --analysis_npz action_mse_analysis.npz \\
    [--heatmap_path action_mse_no_gripper.png]
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np


def compute_mse_matrix(centroids: np.ndarray, exclude_last_dim: int = 1) -> np.ndarray:
    """
    centroids: (n_timesteps, n_seeds, action_dim).
    exclude_last_dim: number of trailing dims to drop (e.g. 1 for gripper).
    Return mse: (n_t, n_t) with mse[T, S] = avg over seeds of mean((a[T,s]-a[S,s])^2) over kept dims.
    """
    n_t, n_seeds, action_dim = centroids.shape
    if exclude_last_dim > 0:
        a = centroids[..., :-exclude_last_dim]  # (n_t, n_seeds, action_dim - 1)
    else:
        a = centroids
    n_t, _, d = a.shape
    mse = np.full((n_t, n_t), np.nan, dtype=np.float64)
    for T in range(n_t):
        for S in range(T, n_t):
            diff = a[T] - a[S]  # (n_seeds, d)
            mse_per_seed = np.mean(diff ** 2, axis=1)
            mse[T, S] = np.mean(mse_per_seed)
    return mse


def main():
    parser = argparse.ArgumentParser(description="Plot MSE heatmap (no gripper) from analysis npz")
    parser.add_argument("--analysis_npz", type=str, required=True, help="Path to action_mse_analysis.npz")
    parser.add_argument("--heatmap_path", type=str, default="action_mse_no_gripper.png", help="Base path; one file per task as {stem}_task_{id}{ext}")
    args = parser.parse_args()

    data = np.load(args.analysis_npz, allow_pickle=True)
    keys = list(data.keys())
    task_ids = []
    for k in keys:
        if k.endswith("_centroids") and k.startswith("task_"):
            # e.g. "task_18_centroids" -> 18
            task_ids.append(int(k.split("_")[1]))
    task_ids = sorted(set(task_ids))

    if not task_ids:
        raise SystemExit("No task_*_centroids keys found in npz")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("matplotlib required for plotting")

    base_path = pathlib.Path(args.heatmap_path)
    stem, ext = base_path.stem, base_path.suffix
    parent = base_path.parent

    for task_id in task_ids:
        ckey = f"task_{task_id}_centroids"
        if ckey not in data:
            continue
        centroids = data[ckey]  # (n_t, n_seeds, action_dim)
        mse = compute_mse_matrix(centroids, exclude_last_dim=1)
        n_t = mse.shape[0]

        # Heatmap: (x, y) = (T, T+K). imshow(A): A[i,j] at (x=j, y=i). So A[S, T] = mse[T, S] -> use mse.T.
        # mse is only filled for S >= T, so plot_mat = mse.T has values where row S >= col T (lower triangle).
        plot_mat = np.copy(mse.T)

        fig, ax = plt.subplots()
        im = ax.imshow(
            plot_mat,
            aspect="auto",
            origin="lower",
            extent=[0, n_t - 1, 0, n_t - 1],
            interpolation="nearest",
            cmap="viridis",
        )
        ax.set_xlabel("T")
        ax.set_ylabel("T + K")
        ax.set_title(f"Task {task_id}: MSE(a[T], a[T+K]) excl. gripper")
        plt.colorbar(im, ax=ax, label="MSE")
        plt.tight_layout()
        out_path = parent / f"{stem}_task_{task_id}{ext}"
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
