"""Unit tests for expert steering vector utilities."""

import numpy as np

from steerable_rl.steer.expert_utils import (
    chunk_cumulative_to_7d,
    classify_expert_steering,
    gripper_absolute_from_chunk,
    translation_subspace_cosine,
)


def test_gripper_hold_when_unchanged():
    g = np.array([0.1, 0.1, 0.1, 0.1])
    assert gripper_absolute_from_chunk(g) == 0.0


def test_gripper_terminal_when_changed():
    g = np.array([0.0, 0.0, 0.0, 1.0])
    assert gripper_absolute_from_chunk(g) == 1.0


def test_translation_subspace_pure_xyz():
    vec7 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert abs(translation_subspace_cosine(vec7) - 1.0) < 1e-6


def test_manipulate_when_high_translation_ratio():
    chunk = np.zeros((5, 7))
    chunk[:, 0] = 0.1
    manipulate, coords, _, cos = classify_expert_steering(
        chunk, manipulate_cosine_threshold=0.9
    )
    assert cos >= 0.9
    assert manipulate
    assert np.allclose(coords, 0)


def test_cardinal_when_low_translation_ratio():
    chunk = np.zeros((5, 7))
    chunk[:, 3] = 0.2
    manipulate, coords, _, cos = classify_expert_steering(
        chunk, manipulate_cosine_threshold=0.99
    )
    assert not manipulate
    assert np.linalg.norm(coords) > 0


def test_chunk_cumulative_to_7d():
    chunk = np.zeros((3, 7))
    chunk[0, :3] = [1, 0, 0]
    chunk[1, :3] = [0, 1, 0]
    vec7 = chunk_cumulative_to_7d(chunk)
    assert np.allclose(vec7[:3], [1, 1, 0])
