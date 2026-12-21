"""Build a LeRobot dataset copy with an extra ``inverted_noise`` field per frame.

Uses ``Pi0.reconstruct_noise`` (flow from actions at t=0 to noise at t=1) via
``policy.Policy.infer_inverted_noise`` so inversion matches training normalization.

Example:

.. code-block:: bash

    python -m dsrl_pi0.noise_inversion.annotate_inverted_noise \\
        --config pi0_libero --checkpoint-dir /path/to/params/parent \\
        --source-repo-id windfromthenorth/one-traj-demos-prioritized \\
        --target-repo-id USER/one-traj-demos-prioritized-inv \\
        --batch-size 16
"""

from __future__ import annotations

import dataclasses
import logging
import pathlib
import shutil
import typing

import numpy as np
import torch
import tyro
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

from openpi.policies import policy_config
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader


def annotate_lerobot_dataset_with_inverted_noise(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    source_repo_id: str,
    target_repo_id: str,
    *,
    num_steps: int = 10,
    batch_size: int = 8,
    num_workers: int = 0,
    skip_norm_stats: bool = False,
) -> pathlib.Path:
    """Iterate the source LeRobot dataset (with OpenPI transforms), compute inverted noise per frame, write a new dataset.

    Returned path is the on-disk root under ``HF_LEROBOT_HOME / target_repo_id``.
    """
    model_config = train_config.model
    data_config = train_config.data.create(train_config.assets_dirs, model_config)
    # Load trajectories from ``source_repo_id`` even when the TrainConfig names another repo (e.g. default fine-tune id).
    data_config = dataclasses.replace(data_config, repo_id=source_repo_id)
    logging.info("Loading LeRobot data from repo_id=%s (norm stats still from checkpoint asset_id).", source_repo_id)

    policy = policy_config.create_trained_policy(train_config, checkpoint_dir)

    source_ds = LeRobotDataset(source_repo_id)
    num_frames = source_ds.num_frames
    ah, ad = model_config.action_horizon, model_config.action_dim

    torch_ds = _data_loader.create_torch_dataset(data_config, model_config.action_horizon, model_config)
    torch_ds = _data_loader.transform_dataset(torch_ds, data_config, skip_norm_stats=skip_norm_stats)
    if len(torch_ds) != num_frames:
        logging.warning(
            "Transformed dataset length %s != source num_frames %s — indices may diverge.",
            len(torch_ds),
            num_frames,
        )

    loader = torch.utils.data.DataLoader(
        typing.cast(torch.utils.data.Dataset, torch_ds),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        collate_fn=_data_loader._collate_fn,
    )

    inverted = np.zeros((num_frames, ah, ad), dtype=np.float32)
    offset = 0
    for batch in loader:
        b = int(np.asarray(batch["actions"]).shape[0])
        result = policy.infer_inverted_noise(batch, num_steps=num_steps)
        inv = np.asarray(result["inverted_noise"])
        if inv.ndim == 2:
            inv = inv[None, ...]
        inverted[offset : offset + b] = inv.astype(np.float32)
        offset += b

    if offset != num_frames:
        raise RuntimeError(
            f"Inverted noise filled {offset} rows but source has {num_frames} frames — check dataset config."
        )

    out_dir = HF_LEROBOT_HOME / target_repo_id
    if out_dir.exists():
        shutil.rmtree(out_dir)

    new_features = dict(source_ds.features)
    new_features["inverted_noise"] = {
        "dtype": "float32",
        "shape": (ah, ad),
        "names": ["action_horizon", "action_dim"],
    }

    target_ds = LeRobotDataset.create(
        repo_id=target_repo_id,
        robot_type=source_ds.meta.robot_type,
        fps=source_ds.fps,
        features=new_features,
        image_writer_threads=8,
        image_writer_processes=4,
    )

    for ep_idx in range(source_ds.num_episodes):
        from_idx = source_ds.episode_data_index["from"][ep_idx].item()
        to_idx = source_ds.episode_data_index["to"][ep_idx].item()
        for fi in range(from_idx, to_idx):
            frame = source_ds[fi]
            clean: dict = {}
            for key, value in frame.items():
                if key in ("frame_index", "episode_index", "task_index", "index", "timestamp"):
                    continue
                if hasattr(value, "numpy"):
                    value = value.numpy()
                if key in ("image", "wrist_image") and value.ndim == 3 and value.shape[0] == 3:
                    value = value.transpose(1, 2, 0)
                clean[key] = value
            clean["inverted_noise"] = inverted[fi]
            if "task" not in clean and "task" in frame:
                t = frame["task"]
                clean["task"] = t if isinstance(t, str) else (t.numpy().decode() if hasattr(t, "numpy") else str(t))
            target_ds.add_frame(clean)
        target_ds.save_episode()
        if (ep_idx + 1) % 20 == 0:
            logging.info("Episodes written: %s / %s", ep_idx + 1, source_ds.num_episodes)

    logging.info("Done. Dataset at %s", out_dir)
    return out_dir


@dataclasses.dataclass
class Args:
    """CLI for annotate_lerobot_dataset_with_inverted_noise."""

    config: str
    checkpoint_dir: str
    source_repo_id: str
    target_repo_id: str
    num_steps: int = 10
    batch_size: int = 8
    num_workers: int = 0
    skip_norm_stats: bool = False
    push_to_hub: bool = False


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    args = tyro.cli(Args)
    cfg = _config.get_config(args.config)
    out = annotate_lerobot_dataset_with_inverted_noise(
        cfg,
        args.checkpoint_dir,
        args.source_repo_id,
        args.target_repo_id,
        num_steps=args.num_steps,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        skip_norm_stats=args.skip_norm_stats,
    )
    if args.push_to_hub:
        ds = LeRobotDataset(args.target_repo_id)
        ds.push_to_hub(private=False, push_videos=True, license="apache-2.0")
        logging.info("Pushed %s to the Hub.", args.target_repo_id)
    logging.info("Wrote %s", out)


if __name__ == "__main__":
    main()
