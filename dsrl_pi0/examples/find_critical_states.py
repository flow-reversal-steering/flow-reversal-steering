#!/usr/bin/env python
"""Find critical (divergence) states from gathered DSRL trajectories.

Loads trajectory data produced by gather_dsrl_base_trajs.py, clusters
trajectories by their end-effector XYZ paths, and identifies the timesteps
where clusters diverge.

Usage:
    python dsrl_pi0/examples/find_critical_states.py gathered_dsrl_trajectories/task_58.npz
    python dsrl_pi0/examples/find_critical_states.py task_58.npz --policy dsrl --n_clusters 3
"""

import argparse
import os
from itertools import combinations
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_xyz_trajectories(npz_path, policy="dsrl"):
    """Extract per-trajectory XYZ arrays from the npz file.

    Both gather_dsrl_base_trajs.py and gather_base_trajs.py use the same
    nested-dict format saved under the ``"data"`` key:
        data[policy][traj_idx][step_idx]["state"]

    gather_base_trajs.py stores a ``"success"`` bool directly inside each
    trajectory dict at ``data[policy][traj_idx]["success"]``.

    Returns
    -------
    trajs : list[np.ndarray]
        Each element is (T_i, 3) — the EEF xyz for one trajectory.
    successes : list[bool] | None
        Per-trajectory success flag (None if not present in the file).
    """
    raw = np.load(npz_path, allow_pickle=True)
    data = raw["data"].item()
    policy_data = data[policy]

    trajs = []
    successes = []
    for traj_idx in sorted(policy_data.keys()):
        traj = policy_data[traj_idx]
        if "success" in traj:
            successes.append(bool(traj["success"]))
        xyz = []
        for step_idx in sorted(k for k in traj.keys() if isinstance(k, int)):
            state = traj[step_idx]["state"]
            xyz.append(state[:3])
        trajs.append(np.array(xyz))

    return trajs, successes if successes else None


def load_full_state_trajectories(npz_path, policy="dsrl"):
    """Extract per-trajectory full proprioceptive state arrays.

    Returns list of (T_i, D) arrays where D is the full state dimension
    (typically 8: eef_pos(3) + eef_axisangle(3) + gripper_qpos(2)).
    """
    raw = np.load(npz_path, allow_pickle=True)
    data = raw["data"].item()
    policy_data = data[policy]

    trajs = []
    for traj_idx in sorted(policy_data.keys()):
        traj = policy_data[traj_idx]
        states = []
        for step_idx in sorted(k for k in traj.keys() if isinstance(k, int)):
            states.append(traj[step_idx]["state"])
        trajs.append(np.array(states))
    return trajs


# ---------------------------------------------------------------------------
# Distance & clustering
# ---------------------------------------------------------------------------

def pad_trajs(trajs):
    """Pad trajectories to the same length by repeating the last state."""
    max_len = max(len(t) for t in trajs)
    padded = []
    for t in trajs:
        if len(t) < max_len:
            pad = np.tile(t[-1:], (max_len - len(t), 1))
            t = np.concatenate([t, pad], axis=0)
        padded.append(t)
    return np.stack(padded), max_len


def dtw_distance(a, b):
    """DTW distance between two (T1, D) and (T2, D) trajectories.

    Returns the total warping cost normalized by the path length, so it's
    comparable across trajectory pairs with different lengths.
    """
    n, m = len(a), len(b)
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = np.linalg.norm(a[i - 1] - b[j - 1])
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1],
                                  cost[i - 1, j - 1])
    # Backtrack to get path length for normalization
    i, j = n, m
    path_len = 0
    while i > 0 or j > 0:
        path_len += 1
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            argmin = np.argmin([cost[i - 1, j - 1], cost[i - 1, j],
                                cost[i, j - 1]])
            if argmin == 0:
                i, j = i - 1, j - 1
            elif argmin == 1:
                i -= 1
            else:
                j -= 1
    return cost[n, m] / max(path_len, 1)


def dtw_alignment(a, b):
    """Return the DTW warping path between two trajectories.

    Returns list of (i, j) index pairs mapping timesteps of *a* to *b*.
    """
    n, m = len(a), len(b)
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = np.linalg.norm(a[i - 1] - b[j - 1])
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1],
                                  cost[i - 1, j - 1])
    path = []
    i, j = n, m
    while i > 0 or j > 0:
        path.append((i - 1, j - 1))
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            argmin = np.argmin([cost[i - 1, j - 1], cost[i - 1, j],
                                cost[i, j - 1]])
            if argmin == 0:
                i, j = i - 1, j - 1
            elif argmin == 1:
                i -= 1
            else:
                j -= 1
    path.reverse()
    return path


def pairwise_distance_matrix(trajs, metric="pointwise"):
    """Compute NxN distance matrix.

    metric="pointwise": mean per-timestep L2 (requires equal-length / padded).
    metric="dtw": DTW distance (handles variable-length natively).
    """
    n = len(trajs)
    D = np.zeros((n, n))
    desc = f"Pairwise distances ({metric})"
    pairs = list(combinations(range(n), 2))
    for i, j in tqdm(pairs, desc=desc):
        if metric == "dtw":
            d = dtw_distance(trajs[i], trajs[j])
        else:
            d = np.mean(np.linalg.norm(trajs[i] - trajs[j], axis=-1))
        D[i, j] = d
        D[j, i] = d
    return D


def cluster_trajectories(trajs, n_clusters, method="ward", metric="pointwise"):
    """Agglomerative clustering; returns labels array of shape (n_trajs,)."""
    D = pairwise_distance_matrix(trajs, metric=metric)
    linkage_method = method if method != "ward" or metric == "pointwise" else "average"
    if metric == "dtw" and method == "ward":
        print("  [note] Ward linkage requires euclidean input; "
              "using 'average' linkage with DTW distances.")
    D_safe = D + 1e-12
    np.fill_diagonal(D_safe, 0.0)
    Z = linkage(squareform(D_safe), method=linkage_method)
    labels = fcluster(Z, t=n_clusters, criterion="maxclust")
    return labels, Z, D


# ---------------------------------------------------------------------------
# Divergence detection
# ---------------------------------------------------------------------------

def find_divergence_points(trajs_padded, labels, threshold_mult=2.0):
    """For every pair of clusters, find the timestep where they first diverge.

    **How it works.** For each cluster pair (A, B) we form the per-timestep
    mean EEF trajectory ``mean_a[t]`` and ``mean_b[t]`` (centroids in XYZ).
    The **inter-cluster separation** at time *t* is
    ``inter_dist[t] = ||mean_a[t] - mean_b[t]||``.

    The **threshold** at each *t* is adaptive: we measure how tightly each
    cluster hugs its own mean at that time (mean L2 distance from member
    trajectories to the centroid), average those two spreads, and multiply by
    ``threshold_mult``. So when clusters are noisy or wide at a given timestep,
    the bar for calling "diverged" rises; when they are tight, a smaller gap
    between centroids is enough to count as divergence. The **critical
    timestep** is the first *t* where ``inter_dist[t] > threshold[t]``; if
    that never happens, there is no divergence for that pair.

    Returns
    -------
    divergence_info : list[dict]
        One entry per cluster pair, with keys:
        - clusters: (c1, c2)
        - diverge_step: int or None
        - inter_dist: (T,) array of inter-cluster distance over time
        - threshold: (T,) array of the adaptive threshold
    """
    unique_labels = np.unique(labels)
    T = trajs_padded.shape[1]
    results = []

    for idx_a, ca in enumerate(unique_labels):
        for cb in unique_labels[idx_a + 1:]:
            mask_a = labels == ca
            mask_b = labels == cb
            mean_a = trajs_padded[mask_a].mean(axis=0)
            mean_b = trajs_padded[mask_b].mean(axis=0)

            inter_dist = np.linalg.norm(mean_a - mean_b, axis=-1)

            spread_a = np.mean(np.linalg.norm(
                trajs_padded[mask_a] - mean_a[None], axis=-1), axis=0)
            spread_b = np.mean(np.linalg.norm(
                trajs_padded[mask_b] - mean_b[None], axis=-1), axis=0)
            avg_spread = (spread_a + spread_b) / 2.0
            threshold = threshold_mult * avg_spread

            above = np.where(inter_dist > threshold)[0]
            diverge_step = int(above[0]) if len(above) > 0 else None

            results.append({
                "clusters": (int(ca), int(cb)),
                "diverge_step": diverge_step,
                "inter_dist": inter_dist,
                "threshold": threshold,
                "mean_a": mean_a,
                "mean_b": mean_b,
            })

    return results


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_results(trajs_padded, labels, div_info, out_dir):
    unique_labels = np.unique(labels)
    cmap = plt.cm.tab10
    colors = {c: cmap(i) for i, c in enumerate(unique_labels)}
    T = trajs_padded.shape[1]
    ts = np.arange(T)

    # --- 1. 3D trajectory plot with cluster colors ---
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    for i, traj in enumerate(trajs_padded):
        c = colors[labels[i]]
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], color=c, alpha=0.4, lw=0.8)
    for d in div_info:
        if d["diverge_step"] is not None:
            s = d["diverge_step"]
            ca, cb = d["clusters"]
            mid = (d["mean_a"][s] + d["mean_b"][s]) / 2
            ax.scatter(*mid, s=120, marker="*", c="red", zorder=5,
                       edgecolors="k", linewidths=0.5)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("EEF XYZ Trajectories (colored by cluster)")
    legend_handles = [plt.Line2D([0], [0], color=colors[c], lw=2,
                                  label=f"Cluster {c} ({(labels==c).sum()} trajs)")
                      for c in unique_labels]
    ax.legend(handles=legend_handles, loc="upper left")
    fig.savefig(os.path.join(out_dir, "trajectories_3d.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)

    # --- 2. Per-axis plots ---
    axis_names = ["X", "Y", "Z"]
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for dim, (ax, name) in enumerate(zip(axes, axis_names)):
        for i, traj in enumerate(trajs_padded):
            ax.plot(ts, traj[:, dim], color=colors[labels[i]], alpha=0.3, lw=0.6)
        for d in div_info:
            if d["diverge_step"] is not None:
                ax.axvline(d["diverge_step"], color="red", ls="--", lw=1.2,
                           alpha=0.7)
        ax.set_ylabel(name)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Timestep")
    axes[0].set_title("Per-axis EEF position (cluster-colored, red = divergence)")
    fig.savefig(os.path.join(out_dir, "trajectories_per_axis.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)

    # --- 3. Divergence distance plots ---
    for d in div_info:
        ca, cb = d["clusters"]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(ts, d["inter_dist"], label="inter-cluster dist", color="blue")
        ax.plot(ts, d["threshold"], label="threshold", color="orange", ls="--")
        if d["diverge_step"] is not None:
            ax.axvline(d["diverge_step"], color="red", ls="--", lw=1.5,
                       label=f"diverge @ t={d['diverge_step']}")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("L2 distance")
        ax.set_title(f"Cluster {ca} vs {cb}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.savefig(os.path.join(out_dir, f"divergence_{ca}_vs_{cb}.png"),
                    dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_pairwise_divergence_eef(trajs_padded, labels, div_info, out_dir):
    """For each cluster pair, EEF XYZ paths for trajectories in those clusters
    only: gray before ``diverge_step``, cluster color from that step onward."""
    unique_labels = np.unique(labels)
    cmap = plt.cm.tab10
    colors = {c: cmap(i) for i, c in enumerate(unique_labels)}
    T = trajs_padded.shape[1]
    ts = np.arange(T)

    for d in div_info:
        ca, cb = d["clusters"]
        s = d["diverge_step"]
        mask_pair = (labels == ca) | (labels == cb)
        idxs = np.where(mask_pair)[0]

        # --- 3D ---
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")
        for i in idxs:
            traj = trajs_padded[i]
            c = colors[labels[i]]
            if s is not None and s > 0:
                ax.plot(traj[:s, 0], traj[:s, 1], traj[:s, 2],
                        color="0.65", alpha=0.35, lw=0.85, zorder=1)
            if s is not None and s < traj.shape[0]:
                ax.plot(traj[s:, 0], traj[s:, 1], traj[s:, 2],
                        color=c, alpha=0.75, lw=1.0, zorder=2)
            elif s is None:
                ax.plot(traj[:, 0], traj[:, 1], traj[:, 2],
                        color="0.55", alpha=0.4, lw=0.85, zorder=1)
        if s is not None:
            mid = (d["mean_a"][s] + d["mean_b"][s]) / 2.0
            ax.scatter(*mid, s=130, marker="*", c="red", zorder=6,
                       edgecolors="k", linewidths=0.5)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        title = f"Clusters {ca} vs {cb} (pair only): gray t < diverge"
        if s is not None:
            title += f", colored t ≥ {s}"
        else:
            title += " (no diverge — all gray)"
        ax.set_title(title)
        leg = [
            plt.Line2D([0], [0], color="0.55", lw=2, label="pre-divergence (gray)"),
            plt.Line2D([0], [0], color=colors[ca], lw=2,
                       label=f"post-divergence cluster {ca}"),
            plt.Line2D([0], [0], color=colors[cb], lw=2,
                       label=f"post-divergence cluster {cb}"),
        ]
        ax.legend(handles=leg, loc="upper left", fontsize=8)
        fig.savefig(
            os.path.join(out_dir, f"pairwise_{ca}_vs_{cb}_eef_3d.png"),
            dpi=150, bbox_inches="tight")
        plt.close(fig)

        # --- Per-axis ---
        axis_names = ["X", "Y", "Z"]
        fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
        for i in idxs:
            traj = trajs_padded[i]
            c = colors[labels[i]]
            for dim, axx in enumerate(axes):
                if s is not None and s > 0:
                    axx.plot(ts[:s], traj[:s, dim], color="0.65",
                             alpha=0.35, lw=0.65)
                if s is not None and s < traj.shape[0]:
                    axx.plot(ts[s:], traj[s:, dim], color=c,
                             alpha=0.75, lw=0.85)
                elif s is None:
                    axx.plot(ts, traj[:, dim], color="0.55",
                             alpha=0.4, lw=0.65)
        if s is not None:
            for axx in axes:
                axx.axvline(s, color="red", ls="--", lw=1.2, alpha=0.75)
        for dim, (axx, name) in enumerate(zip(axes, axis_names)):
            axx.set_ylabel(name)
            axx.grid(True, alpha=0.3)
        axes[-1].set_xlabel("Timestep")
        axes[0].set_title(
            f"Pairwise EEF ({ca} vs {cb}): gray before diverge, colored after")
        fig.savefig(
            os.path.join(out_dir, f"pairwise_{ca}_vs_{cb}_eef_axes.png"),
            dpi=150, bbox_inches="tight")
        plt.close(fig)


def print_summary(labels, div_info, trajs, successes=None):
    unique_labels = np.unique(labels)
    print(f"\n{'='*60}")
    print(f"Clustering Summary: {len(unique_labels)} clusters from {len(labels)} trajectories")
    print(f"{'='*60}")
    for c in unique_labels:
        mask = labels == c
        lengths = [len(trajs[i]) for i in range(len(trajs)) if mask[i]]
        if successes is not None:
            cluster_succ = [successes[i] for i in range(len(trajs)) if mask[i]]
            sr = np.mean(cluster_succ)
            sr_str = f"{sr:.0%} ({sum(cluster_succ)}/{len(cluster_succ)})"
        else:
            sr_str = "N/A"
        print(f"  Cluster {c}: {mask.sum()} trajs, "
              f"avg length {np.mean(lengths):.0f} steps, "
              f"success={sr_str}")

    print(f"\nDivergence Points:")
    print(f"{'-'*60}")
    for d in div_info:
        ca, cb = d["clusters"]
        s = d["diverge_step"]
        if s is not None:
            xyz_a = d["mean_a"][s]
            xyz_b = d["mean_b"][s]
            dist = np.linalg.norm(xyz_a - xyz_b)
            print(f"  Cluster {ca} vs {cb}: diverge at step {s}  "
                  f"(dist={dist:.4f})")
            print(f"    mean_xyz_A = [{xyz_a[0]:.4f}, {xyz_a[1]:.4f}, {xyz_a[2]:.4f}]")
            print(f"    mean_xyz_B = [{xyz_b[0]:.4f}, {xyz_b[1]:.4f}, {xyz_b[2]:.4f}]")
        else:
            print(f"  Cluster {ca} vs {cb}: no clear divergence detected")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Cluster trajectories and find divergence points")
    parser.add_argument("npz_path", type=str,
                        help="Path to the gathered trajectories npz file")
    parser.add_argument("--policy", type=str, default="dsrl",
                        choices=["base", "dsrl"],
                        help="Which policy's trajectories to analyse")
    parser.add_argument("--n_clusters", type=int, default=2,
                        help="Number of trajectory clusters")
    parser.add_argument("--threshold_mult", type=float, default=2.0,
                        help="Multiplier on intra-cluster spread for divergence threshold")
    parser.add_argument("--cluster_method", type=str, default="ward",
                        help="Linkage method for agglomerative clustering")
    parser.add_argument("--distance", type=str, default="pointwise",
                        choices=["pointwise", "dtw"],
                        help="Distance metric: 'pointwise' (fast, timestamp-aligned) "
                             "or 'dtw' (handles speed variation)")
    parser.add_argument("--plot_only", action="store_true",
                        help="Only draw XYZ trajectory plots (no clustering)")
    parser.add_argument("--out_dir", type=str, default=None,
                        help="Output directory for plots (default: alongside npz)")
    args = parser.parse_args()

    if args.out_dir is None:
        base = os.path.splitext(args.npz_path)[0]
        args.out_dir = f"{base}_critical_states"
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading trajectories from {args.npz_path} (policy={args.policy})")
    trajs, successes = load_xyz_trajectories(args.npz_path, policy=args.policy)
    full_state_trajs = load_full_state_trajectories(args.npz_path, policy=args.policy)
    print(f"Loaded {len(trajs)} trajectories, "
          f"lengths: {[len(t) for t in trajs]}")
    if successes is not None:
        n_s = sum(successes)
        print(f"  successes: {n_s}/{len(successes)} "
              f"({n_s/len(successes)*100:.0f}%)")

    trajs_padded, max_len = pad_trajs(trajs)
    full_state_padded, _ = pad_trajs(full_state_trajs)
    print(f"Padded to max length {max_len}, shape {trajs_padded.shape}")

    if args.plot_only:
        if successes is not None:
            labels = np.array([1 + int(not s) for s in successes])
        else:
            labels = np.ones(len(trajs), dtype=int)
        plot_results(trajs_padded, labels, [], args.out_dir)
        print(f"\nTrajectory plots saved to {args.out_dir}/")
        return

    cluster_input = trajs if args.distance == "dtw" else trajs_padded
    labels, Z, D = cluster_trajectories(
        cluster_input, args.n_clusters, method=args.cluster_method,
        metric=args.distance)
    print(f"Clustered with metric={args.distance}")

    div_info = find_divergence_points(
        trajs_padded, labels, threshold_mult=args.threshold_mult)

    print_summary(labels, div_info, trajs, successes=successes)

    # Save dendrogram
    fig, ax = plt.subplots(figsize=(12, 5))
    dendrogram(Z, ax=ax, color_threshold=0)
    ax.set_title("Trajectory Clustering Dendrogram")
    ax.set_xlabel("Trajectory index")
    ax.set_ylabel("Distance")
    fig.savefig(os.path.join(args.out_dir, "dendrogram.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)

    plot_results(trajs_padded, labels, div_info, args.out_dir)
    plot_pairwise_divergence_eef(trajs_padded, labels, div_info, args.out_dir)

    # Save machine-readable results
    results = {
        "labels": labels,
        "n_clusters": args.n_clusters,
        "policy": args.policy,
        "npz_path": os.path.abspath(args.npz_path),
        "distance_metric": args.distance,
    }
    if successes is not None:
        results["successes"] = np.array(successes)
    for d in div_info:
        ca, cb = d["clusters"]
        key = f"div_{ca}_{cb}"
        results[f"{key}_step"] = d["diverge_step"]
        if d["diverge_step"] is not None:
            s = d["diverge_step"]
            results[f"{key}_xyz_a"] = d["mean_a"][s]
            results[f"{key}_xyz_b"] = d["mean_b"][s]
            mask_a = labels == ca
            mask_b = labels == cb
            results[f"{key}_full_state_a"] = full_state_padded[mask_a, s].mean(axis=0)
            results[f"{key}_full_state_b"] = full_state_padded[mask_b, s].mean(axis=0)
            results[f"{key}_full_state_mid"] = (
                full_state_padded[mask_a, s].mean(axis=0)
                + full_state_padded[mask_b, s].mean(axis=0)
            ) / 2.0
        results[f"{key}_inter_dist"] = d["inter_dist"]
    np.savez(os.path.join(args.out_dir, "critical_states.npz"), **results)

    print(f"\nPlots and data saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
