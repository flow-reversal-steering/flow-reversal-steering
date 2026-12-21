#!/usr/bin/env python3
"""Minimal FRS loop with Cosmos Reasoner + the same paper single prompt.

Terminal A (GPU 1)::

    bash libero_evals_openpi/scripts/serve_vlm_vllm.sh cosmos3

Then run this skeleton (or a full eval with ``VLM_BACKEND=cosmos3``).
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from steerable_rl.steer import frs
from steerable_rl.steer.config import VlmSteeringConfig
from steerable_rl.steer.harnesses import CosmosHarness


def main() -> None:
    harness = CosmosHarness(
        preset="cosmos3",
        base_url="http://127.0.0.1:8000/v1",
    )
    print(f"Harness ready: {type(harness).__name__} preset={harness.preset}")

    # --- load policy (π₀.₅ LIBERO) ---
    policy = None  # replace with a real policy before running FRS
    if policy is None:
        print("Skeleton only: load a policy, then call harness.query + frs.*")
        return

    frs_cfg = VlmSteeringConfig()
    horizon = frs.policy_action_horizon(policy)
    rng = np.random.default_rng(0)

    annotated_image = Image.new("RGB", (256, 256), color=(128, 128, 128))
    language = "put the black bowl on top of the cabinet"
    policy_obs: dict = {}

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
