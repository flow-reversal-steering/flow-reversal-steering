#!/usr/bin/env python3
"""Minimal FRS loop with the paper Gemini single-prompt harness.

Requires ``GEMINI_API_KEY`` and a loaded π₀.₅ policy (``OPENPI_ROOT``).

This is a *skeleton*: wire ``annotated_image`` / ``policy_obs`` from your env.
For a full LIBERO eval, use::

    uv run python libero_evals_openpi/launcher/run_eval.py \\
      --conf libero_evals_openpi/conf/vlm/easy_15_zero_shot.yaml
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image

from steerable_rl.steer import frs
from steerable_rl.steer.config import VlmSteeringConfig
from steerable_rl.steer.harnesses import GeminiPaperHarness


def main() -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("Set GEMINI_API_KEY for GeminiPaperHarness")

    # --- load policy (π₀.₅ LIBERO) ---
    # from steerable_rl.serve.policy import load_policy
    # policy = load_policy("pi05_libero", checkpoint_dir)
    policy = None  # replace with a real policy before running FRS
    if policy is None:
        print("Skeleton only: load a policy, then call harness.query + frs.*")
        harness = GeminiPaperHarness()
        print(f"Harness ready: {type(harness).__name__}")
        return

    harness = GeminiPaperHarness()
    frs_cfg = VlmSteeringConfig()
    horizon = frs.policy_action_horizon(policy)
    rng = np.random.default_rng(0)

    # annotated third-person RGB (plumb line on gripper) + language
    annotated_image = Image.new("RGB", (256, 256), color=(128, 128, 128))
    language = "put the black bowl on top of the cabinet"
    policy_obs: dict = {}  # policy observation dict from env

    hint = harness.query(annotated_image, language)
    if hint.fine:
        noises = rng.normal(size=(1, horizon, 32))
    else:
        expert = harness.decode_action(hint, policy, action_horizon=horizon)
        noises = frs.reverse_infer_noises(
            policy, policy_obs, expert[..., :7], frs_cfg
        )
    actions = frs.denoise_with_noise(policy, policy_obs, noises, frs_cfg, rng=rng)
    print("FRS action chunk shape:", np.asarray(actions).shape)


if __name__ == "__main__":
    main()
