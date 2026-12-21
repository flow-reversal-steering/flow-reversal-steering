"""Expert-policy steering: query expert chunk, map to FRS motion hint."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from steerable_rl.serve.dual_policy import DualPolicyBundle, policy_device
from steerable_rl.steer import frs
from steerable_rl.steer.expert_config import ExpertSteeringConfig
from steerable_rl.steer.expert_utils import (
    build_expert_steering_metadata,
    classify_expert_steering,
)
from steerable_rl.steer.registry import resolve_steering_action_fn

logger = logging.getLogger(__name__)


@dataclass
class ExpertSteeringPlan:
    action_chunk: np.ndarray
    expert_output: dict[str, Any]
    noises: np.ndarray
    unnormalized_expert_action: np.ndarray
    expert_chunk: np.ndarray


class ExpertSteeringPipeline:
    """Query expert policy (GPU 1), steer base policy (GPU 0) via FRS."""

    def __init__(self, cfg: ExpertSteeringConfig, policies: DualPolicyBundle):
        self._cfg = cfg
        self._base = policies.base
        self._expert = policies.expert
        self._base_device = policies.base_device
        self._expert_device = policies.expert_device
        self._steering_action_fn = resolve_steering_action_fn(cfg.steering_action_strategy)
        self._action_horizon = frs.policy_action_horizon(self._base)
        logger.info(
            "Expert steering: base_device=%s expert_device=%s action_horizon=%s "
            "manipulate_cosine_threshold=%.3f",
            self._base_device,
            self._expert_device,
            self._action_horizon,
            cfg.manipulate_cosine_threshold,
        )

    def plan_replan(
        self,
        *,
        policy_obs: dict,
        expert_obs: dict,
        rng: np.random.Generator,
    ) -> ExpertSteeringPlan:
        with policy_device(self._expert, self._expert_device):
            expert_raw = self._expert.infer(expert_obs)["actions"]
        expert_chunk = np.asarray(expert_raw, dtype=np.float32)
        if expert_chunk.ndim == 3:
            expert_chunk = expert_chunk[0]

        meta = build_expert_steering_metadata(
            expert_chunk,
            manipulate_cosine_threshold=self._cfg.manipulate_cosine_threshold,
            gripper_change_threshold=self._cfg.gripper_change_threshold,
        )
        manipulate = bool(meta["manipulate"])
        coords = np.array(meta["coords"], dtype=np.float64)

        noise_shape = (1, self._action_horizon, 32)
        expert_actions_7 = None
        if manipulate:
            unnormalized_expert_action = np.zeros([1, self._action_horizon, 32])
            noises = rng.normal(size=noise_shape)
        else:
            unnormalized_expert_action = self._steering_action_fn(
                coords,
                self._base,
                cardinal_magnitude=self._cfg.cardinal_magnitude,
                full_chunk_len=self._action_horizon,
            )
            expert_actions_7 = frs.align_expert_actions(
                np.asarray(unnormalized_expert_action)[..., :7], self._action_horizon
            )
            if self._cfg.execute_steering_actions:
                noises = rng.normal(size=noise_shape)
            elif self._cfg.steering_method == "frs":
                with policy_device(self._base, self._base_device):
                    noises = frs.reverse_infer_noises(
                        self._base,
                        policy_obs,
                        expert_actions_7,
                        self._cfg,
                    )
            else:
                raise NotImplementedError(
                    f"Unsupported steering_method: {self._cfg.steering_method!r}"
                )

        if self._cfg.execute_steering_actions and not manipulate and expert_actions_7 is not None:
            action_chunk = np.asarray(expert_actions_7)
            if action_chunk.ndim == 3:
                action_chunk = action_chunk[0]
        elif self._cfg.steering_method == "frs":
            with policy_device(self._base, self._base_device):
                action_chunk = frs.denoise_with_noise(
                    self._base, policy_obs, noises, self._cfg, rng=rng
                )
        else:
            raise NotImplementedError(
                f"Unsupported steering_method: {self._cfg.steering_method!r}"
            )

        _, _, vec7, cos = classify_expert_steering(
            expert_chunk,
            manipulate_cosine_threshold=self._cfg.manipulate_cosine_threshold,
            gripper_change_threshold=self._cfg.gripper_change_threshold,
        )
        logger.info(
            "Expert steering replan: manipulate=%s subspace_cosine=%.3f coords=%s vec7[:3]=%s",
            manipulate,
            cos,
            coords.tolist(),
            np.round(vec7[:3], 4).tolist(),
        )

        return ExpertSteeringPlan(
            action_chunk=action_chunk,
            expert_output=meta,
            noises=np.asarray(noises),
            unnormalized_expert_action=np.asarray(unnormalized_expert_action)[..., :7],
            expert_chunk=expert_chunk,
        )
