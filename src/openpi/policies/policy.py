from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy

_OBS_IS_LEAF = lambda x: isinstance(x, (list, np.ndarray, jnp.ndarray))


def _ensure_obs_batch_dim(tree: dict) -> dict:
    """Add a leading batch axis for steering helpers that expect batched leaves."""

    def _maybe_batch(x):
        if not _OBS_IS_LEAF(x):
            return x
        arr = np.asarray(x)
        if arr.ndim == 3 and arr.shape[-1] in (1, 3, 4):
            return arr[np.newaxis, ...]
        if arr.ndim == 1:
            return arr[np.newaxis, ...]
        return arr

    return jax.tree.map(_maybe_batch, tree, is_leaf=_OBS_IS_LEAF)


def _stack_batched_inputs(obs: dict, input_transform) -> tuple[dict, int]:
    inputs = jax.tree.map(lambda x: x, obs)
    inputs = _ensure_obs_batch_dim(inputs)
    batch_size = int(jax.tree.leaves(inputs, is_leaf=_OBS_IS_LEAF)[0].shape[0])
    stacked = jax.tree.map(
        lambda *xs: np.stack(xs),
        *[
            input_transform(jax.tree.map(lambda x: x[i], inputs, is_leaf=_OBS_IS_LEAF))
            for i in range(batch_size)
        ],
    )
    return stacked, batch_size


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
            self._sample_actions_multiple = model.sample_multiaction
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(
                model.sample_actions,
                static_argnames=("embedding_manager", "num_steps", "t_start"),
            )
            #self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._sample_actions_multiple = model.sample_multiaction # nnx_utils.module_jit(model.sample_multiaction)
            if hasattr(model, "reconstruct_noise"):
                self._reconstruct_noise = nnx_utils.module_jit(
                    model.reconstruct_noise,
                    static_argnames=("embedding_manager", "num_steps"),
                )
            else:
                self._reconstruct_noise = None
            self._rng = rng or jax.random.key(0)
    
    def infer_multiple(self, obs: dict, count: int, *, noise: np.ndarray | None = None, **kwargs) -> dict:
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        sample_kwargs.update(kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        # breakpoint()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions_multiple(sample_rng_or_pytorch_device, observation, n_sample_actions=count, **sample_kwargs),
        }
    
        # print(f"Multi: {outputs['actions'].shape}")
        # shape: (n_sample_actions, batch_size, action_horizon, action_dim)
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[:, 0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[:, 0, ...]), outputs)

        outputs = self._output_transform(outputs)
        # print(f"Outputs: {outputs['actions'].shape}")
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None, **kwargs) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: x if isinstance(x, str) else jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        # Update with any dynamic kwargs passed to infer
        sample_kwargs.update(kwargs)
        
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        # print(f"Single: {outputs['actions'].shape}")
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        outputs = self._output_transform(outputs)
        # print(f"Outputs: {outputs['actions'].shape}")
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    def normalize_actions(self, obs_with_action, padding_value: float | None = None) -> np.ndarray:
        """Normalize action targets using the same input transforms as inference (steering)."""
        assert "actions" in obs_with_action, "obs_with_action must include 'actions' key for normalization."
        action_size = obs_with_action["actions"].shape[-1]
        inputs, _batch_size = _stack_batched_inputs(obs_with_action, self._input_transform)
        normalized_actions = np.array(inputs["actions"])
        if padding_value is not None and normalized_actions.shape[-1] > action_size:
            normalized_actions[..., action_size:] = padding_value
        return normalized_actions

    def reverse_infer(
        self,
        obs: dict,
        normalized_action: np.ndarray | None = None,
        padding_value: float | None = None,
        sample_kwargs: dict | None = None,
    ) -> dict:  # type: ignore[misc]
        """Flow reversal for steering (requires model.reconstruct_noise on will pi0)."""
        if self._reconstruct_noise is None:
            raise NotImplementedError(
                "reverse_infer is not implemented for this model since it does not have reconstruct_noise."
            )

        if normalized_action is not None:
            assert "actions" not in obs, "obs should not include 'actions' when normalized_action is provided."
        else:
            assert "actions" in obs, "obs must include 'actions' when normalized_action is not provided."
            new_obs_for_normalization = obs.copy()
            normalized_action = self.normalize_actions(new_obs_for_normalization, padding_value=padding_value)
            obs.pop("actions")

        inputs, _batch_size = _stack_batched_inputs(obs, self._input_transform)
        if self._is_pytorch_model:
            raise NotImplementedError("reverse_infer is not implemented for PyTorch models.")

        inputs = jax.tree.map(lambda x: jnp.asarray(x), inputs, is_leaf=_OBS_IS_LEAF)
        self._rng, sample_rng = jax.random.split(self._rng)
        if sample_kwargs is None:
            sample_kwargs = dict(self._sample_kwargs)

        observation = _model.Observation.from_dict(inputs)
        return {
            "state": inputs["state"],
            "noise": self._reconstruct_noise(sample_rng, observation, normalized_action, **sample_kwargs),
        }

    def infer_inverted_noise(
        self,
        obs: dict,
        *,
        actions: np.ndarray | jax.Array | None = None,
        num_steps: int = 10,
        embedding_manager: Any | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Map normalized action chunks to inverted noise (t=0 → t=1) for DSRL VLM steering."""
        del kwargs
        if self._is_pytorch_model or self._reconstruct_noise is None:
            raise NotImplementedError(
                "infer_inverted_noise requires a JAX Pi0 checkpoint with reconstruct_noise implemented."
            )

        inputs: dict[str, Any] = jax.tree.map(lambda x: x, obs)
        if actions is not None:
            inputs["actions"] = actions
        if "actions" not in inputs:
            raise ValueError('infer_inverted_noise requires "actions" in obs or the actions= keyword.')
        inputs = self._input_transform(inputs)

        acts = jnp.asarray(inputs["actions"])
        st = jnp.asarray(inputs["state"])
        pre_batched = acts.ndim == 3 and st.ndim >= 2 and st.shape[0] == acts.shape[0]

        def _obs_leaf_to_jax(x: Any) -> Any:
            return x if isinstance(x, str) else jnp.asarray(x)

        start_time = time.monotonic()
        if pre_batched:
            self._rng, noise_rng = jax.random.split(self._rng)
            inputs_jax = jax.tree.map(_obs_leaf_to_jax, inputs)
            observation = _model.Observation.from_dict(inputs_jax)
            inverted = self._reconstruct_noise(
                noise_rng,
                observation,
                acts,
                num_steps=num_steps,
                embedding_manager=embedding_manager,
            )
            outputs = {
                "state": inputs_jax["state"],
                "inverted_noise": np.asarray(inverted),
            }
        else:

            def _repeat_obs_only(x: Any) -> jax.Array | str:
                if isinstance(x, str):
                    return x
                arr = jnp.asarray(x)
                bs = int(acts.shape[0]) if acts.ndim == 3 else 1
                if bs > 1:
                    return jnp.repeat(arr[np.newaxis, ...], bs, axis=0)
                return arr[np.newaxis, ...]

            batched: dict[str, Any] = jax.tree.map(
                _repeat_obs_only, {k: v for k, v in inputs.items() if k != "actions"}
            )
            acts_b = acts if acts.ndim == 3 else acts[None, ...]
            batched["actions"] = acts_b
            self._rng, noise_rng = jax.random.split(self._rng)
            observation = _model.Observation.from_dict(jax.tree.map(_obs_leaf_to_jax, batched))
            inverted = self._reconstruct_noise(
                noise_rng,
                observation,
                acts_b,
                num_steps=num_steps,
                embedding_manager=embedding_manager,
            )
            outputs = {
                "state": batched["state"],
                "inverted_noise": np.asarray(inverted),
            }
            if acts_b.shape[0] == 1:
                outputs = jax.tree.map(
                    lambda x: x[0, ...] if getattr(x, "ndim", 0) > 0 else x, outputs
                )

        outputs["policy_timing"] = {"infer_ms": (time.monotonic() - start_time) * 1000}
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict, **kwargs) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs, **kwargs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
