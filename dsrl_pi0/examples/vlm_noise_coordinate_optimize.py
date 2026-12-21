"""
Coordinate-wise finite-difference optimization in Pi0 noise space (legacy import path).

Implementation: ``examples.vlm_steering.noise_steering.steering_gradient_steps``.
"""

try:
    from examples.vlm_steering.noise_steering.steering_gradient_steps import (
        infer_pi0_coordinate_optimize_noise,
    )
except ModuleNotFoundError:  # pragma: no cover
    from dsrl_pi0.examples.vlm_steering.noise_steering.steering_gradient_steps import (
        infer_pi0_coordinate_optimize_noise,
    )

__all__ = ["infer_pi0_coordinate_optimize_noise"]
