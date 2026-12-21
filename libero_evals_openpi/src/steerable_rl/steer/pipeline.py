"""Modular VLM + FRS steering pipeline (upstream ``libero_vlm_steering_evals_minimal``)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

import steerable_rl.utils.vlm_utils as vlm_utils
from steerable_rl.steer import frs
from steerable_rl.steer.annotate import annotate_expert_image
from steerable_rl.steer.config import VlmSteeringConfig
from steerable_rl.steer.harness import SteeringHarness, SteeringHint
from steerable_rl.steer.harnesses.factory import make_harness

logger = logging.getLogger(__name__)


@dataclass
class SteeringPlan:
    """One replan step: action chunk to execute plus logging artifacts."""

    action_chunk: np.ndarray
    vlm_output: dict[str, Any]
    noises: np.ndarray
    unnormalized_expert_action: np.ndarray
    expert_image: Image.Image
    prompt: str
    gripper_pixel: tuple[float, float] | None = None


class SteeringPipeline:
    """Annotate frame → harness.query → decode action → FRS reverse + denoise.

    Prefer injecting a :class:`SteeringHarness` (Gemini paper / Cosmos). If omitted,
    one is built from ``cfg`` via :func:`make_harness`.
    """

    def __init__(
        self,
        cfg: VlmSteeringConfig,
        policy,
        *,
        harness: SteeringHarness | None = None,
    ):
        self._cfg = cfg
        self._policy = policy
        self._harness = harness or make_harness(cfg=cfg)

        if cfg.steering_method not in ("frs", "partial_noise", "sample_and_rank"):
            raise NotImplementedError(f"Unsupported steering_method: {cfg.steering_method!r}")

        # FRS noise / reverse-infer tensors always match the loaded policy horizon.
        self._action_horizon = frs.policy_action_horizon(policy)
        logger.info(
            "VLM steering: harness=%s policy action_horizon=%s (FRS decode); "
            "env executes chunk_steps from experiment conf (not vlm yaml)",
            type(self._harness).__name__,
            self._action_horizon,
        )

    @property
    def harness(self) -> SteeringHarness:
        return self._harness

    def plan_replan(
        self,
        *,
        policy_obs: dict,
        task_description: str,
        vlm_rgb: np.ndarray,
        eef_pos: np.ndarray,
        camera_transform_matrix: np.ndarray,
        env,
        rng: np.random.Generator,
    ) -> SteeringPlan:
        """Run harness query + FRS for one action chunk."""
        expert_img = Image.fromarray(vlm_rgb)
        pixel_coords = vlm_utils.project_to_pixels(eef_pos, camera_transform_matrix)
        expert_img = annotate_expert_image(
            expert_img,
            eef_pos=eef_pos,
            camera_transform_matrix=camera_transform_matrix,
            env=env,
            annotation=self._cfg.image_annotations,
        )

        hint: SteeringHint = self._harness.query(
            expert_img,
            task_description,
            pixel_coords=pixel_coords,
        )
        output_dict = dict(hint.raw)
        output_dict.setdefault("fine", hint.fine)
        output_dict.setdefault("coords", hint.coords.tolist())
        if hint.motion_amount is not None:
            output_dict.setdefault("motion_amount", hint.motion_amount)

        noise_shape = (1, self._action_horizon, 32)
        if hint.fine:
            unnormalized_expert_action = np.zeros(
                [1, self._action_horizon, 32], dtype=np.float32
            )
            noises = rng.normal(size=noise_shape)
            expert_actions_7 = unnormalized_expert_action[..., :7]
        else:
            unnormalized_expert_action = self._harness.decode_action(
                hint,
                self._policy,
                action_horizon=self._action_horizon,
            )
            expert_actions_7 = frs.align_expert_actions(
                np.asarray(unnormalized_expert_action)[..., :7], self._action_horizon
            )

            if self._cfg.execute_steering_actions:
                noises = rng.normal(size=noise_shape)
            elif self._cfg.steering_method == "frs":
                noises = frs.reverse_infer_noises(
                    self._policy,
                    policy_obs,
                    expert_actions_7,
                    self._cfg,
                )
            elif self._cfg.steering_method in ("partial_noise", "sample_and_rank"):
                noises = np.zeros(noise_shape, dtype=np.float32)
            else:
                raise NotImplementedError(
                    f"Unsupported steering_method: {self._cfg.steering_method!r}"
                )

        if self._cfg.execute_steering_actions and not hint.fine:
            action_chunk = np.asarray(expert_actions_7)
            if action_chunk.ndim == 3:
                action_chunk = action_chunk[0]
        elif hint.fine or self._cfg.steering_method == "frs":
            action_chunk = frs.denoise_with_noise(
                self._policy, policy_obs, noises, self._cfg, rng=rng
            )
        elif self._cfg.steering_method == "partial_noise":
            action_chunk, noises = frs.partial_noise_and_denoise(
                self._policy,
                policy_obs,
                expert_actions_7,
                self._cfg,
                rng=rng,
            )
        elif self._cfg.steering_method == "sample_and_rank":
            action_chunk, noises, best_idx = frs.sample_and_rank(
                self._policy,
                policy_obs,
                expert_actions_7,
                self._cfg,
            )
            output_dict["sample_and_rank_index"] = best_idx
        else:
            raise NotImplementedError(
                f"Unsupported steering_method: {self._cfg.steering_method!r}"
            )

        return SteeringPlan(
            action_chunk=action_chunk,
            vlm_output=output_dict,
            noises=np.asarray(noises),
            unnormalized_expert_action=np.asarray(unnormalized_expert_action)[..., :7],
            expert_image=expert_img,
            prompt=hint.prompt,
            gripper_pixel=(float(pixel_coords[0]), float(pixel_coords[1])),
        )
