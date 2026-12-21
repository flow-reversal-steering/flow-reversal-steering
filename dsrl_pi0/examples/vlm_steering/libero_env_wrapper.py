"""
Thin LIBERO ControlEnv wrapper (same logic as ``teleop.robosuite_teleop.LiberoEnvWrapper``).

Defined here so steering scripts do **not** import ``teleop.robosuite_teleop``, which sets
``robosuite.macros.IMAGE_CONVENTION`` to ``"opencv"`` at import time. DSRL training builds the env via
``examples.train_sim_variable._get_libero_env`` (plain ``OffScreenRenderEnv``) and never sets that
macro, so importing teleop would change camera orientation relative to ``obs_to_vlm_rgb`` /
``obs_to_pi_zero_input``.
"""
from __future__ import annotations

from robosuite.utils.errors import RandomizationError


class LiberoEnvWrapper:
    """Wrapper to make LIBERO ControlEnv compatible with reset/step without the buggy ControlEnv.reset()."""

    def __init__(self, env):
        self.libero_env = env
        self.env = env.env

    def reset(self):
        success = False
        while not success:
            try:
                return self.env.reset()
            except RandomizationError:
                continue

    def step(self, action):
        return self.libero_env.step(action)

    def render(self):
        return self.env.render()

    def close(self):
        return self.libero_env.close()

    def _check_success(self):
        return self.libero_env.check_success()

    def __getattr__(self, name):
        return getattr(self.env, name)
