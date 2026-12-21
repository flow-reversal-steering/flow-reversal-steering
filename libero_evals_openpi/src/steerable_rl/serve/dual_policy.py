"""Load base + expert policies on separate GPUs."""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass

import jax

from steerable_rl.eval.checkpoint_resolver import ResolvedPolicy
from steerable_rl.serve.env import configure_serve_env
from steerable_rl.serve.policy import load_policy

logger = logging.getLogger(__name__)


@dataclass
class DualPolicyBundle:
    base: object
    expert: object
    base_device: int
    expert_device: int


def _visible_gpu_count() -> int:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not raw.strip():
        return len(jax.devices("gpu")) or len(jax.devices())
    return len([x for x in raw.split(",") if x.strip() != ""])


def validate_dual_gpu_layout(base_device: int, expert_device: int) -> None:
    n = _visible_gpu_count()
    if n < 2:
        raise RuntimeError(
            f"Expert steering expects at least 2 GPUs (CUDA_VISIBLE_DEVICES with 2 ids); "
            f"visible count={n}. Set e.g. export CUDA_VISIBLE_DEVICES=0,1"
        )
    if base_device == expert_device:
        raise ValueError(
            f"base_device and expert_device must differ (got {base_device})"
        )


@contextmanager
def policy_device(policy, device_index: int):
    """Run inference on a specific JAX GPU (no-op for PyTorch policies with fixed device)."""
    if getattr(policy, "_is_pytorch_model", False):
        yield policy._pytorch_device
        return
    devices = jax.devices("gpu")
    if not devices:
        devices = jax.devices()
    idx = min(max(device_index, 0), len(devices) - 1)
    with jax.default_device(devices[idx]):
        yield devices[idx]


def load_dual_policies(
    base: ResolvedPolicy,
    expert: ResolvedPolicy,
    *,
    base_device: int = 0,
    expert_device: int = 1,
) -> DualPolicyBundle:
    """Load base on ``cuda:{base_device}`` / JAX gpu:{base_device}, expert on expert_device."""
    validate_dual_gpu_layout(base_device, expert_device)
    configure_serve_env()

    logger.info(
        "Loading base policy %s on device %s",
        base.model_family,
        base_device,
    )
    base_policy = load_policy(
        base.model_family,
        base.pretrained_checkpoint,
        device_id=base_device,
    )
    logger.info(
        "Loading expert policy %s on device %s",
        expert.model_family,
        expert_device,
    )
    expert_policy = load_policy(
        expert.model_family,
        expert.pretrained_checkpoint,
        device_id=expert_device,
    )
    return DualPolicyBundle(
        base=base_policy,
        expert=expert_policy,
        base_device=base_device,
        expert_device=expert_device,
    )
